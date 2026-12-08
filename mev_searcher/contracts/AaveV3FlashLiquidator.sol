// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/**
 * @title AaveV3FlashLiquidator
 * @notice Atomic zero-principal flash-loan liquidator compatible with BOTH:
 *         - HyperLend (HyperEVM Mainnet) : Pool = 0x00A89d7a5A02160f20150EbEA7a2b5E4879A1A8b
 *         - Tydro     (Ink L2 Mainnet)   : Pool = 0x2816cf15F6d2A220E789aA011D5EE4eB6c47FEbA
 *
 * Execution Flow (100% atomic — reverts cleanly if unprofitable or front-run):
 *   1. Owner calls `executeFlashLiquidation(...)`
 *   2. Calls `POOL.flashLoanSimple(address(this), debtAsset, debtToCover, params, 0)` (0.05% fee, $0 principal)
 *   3. Inside `executeOperation`:
 *      a) Verifies `msg.sender == address(POOL)` and `initiator == address(this)`
 *      b) Approves & executes `POOL.liquidationCall(collateralAsset, debtAsset, borrower, debtToCover, false)`
 *         receiving seized collateral + 5%-15% protocol liquidation bonus
 *      c) Swaps seized `collateralAsset -> debtAsset` via on-chain V3 router (`exactInputSingle`)
 *      d) Enforces `debtAfter >= amountOwed + minProfit` (atomic revert if slippage/front-run eats profit!)
 *      e) Approves `amountOwed` back to `POOL` and transfers net profit directly to `owner`
 */

interface IERC20 {
    function balanceOf(address account) external view returns (uint256);
    function approve(address spender, uint256 value) external returns (bool);
    function transfer(address to, uint256 value) external returns (bool);
}

interface IPool {
    function flashLoanSimple(
        address receiverAddress,
        address asset,
        uint256 amount,
        bytes calldata params,
        uint16 referralCode
    ) external;

    function liquidationCall(
        address collateralAsset,
        address debtAsset,
        address user,
        uint256 debtToCover,
        bool receiveAToken
    ) external;
}

interface ISwapRouterV3 {
    struct ExactInputSingleParams {
        address tokenIn;
        address tokenOut;
        uint24 fee;
        address recipient;
        uint256 deadline;
        uint256 amountIn;
        uint256 amountOutMinimum;
        uint160 sqrtPriceLimitX96;
    }

    function exactInputSingle(ExactInputSingleParams calldata params) external payable returns (uint256 amountOut);
}

contract AaveV3FlashLiquidator {
    address public immutable OWNER;
    IPool public immutable POOL;

    struct LiqParams {
        address collateralAsset;
        address borrower;
        address swapRouter;
        uint24 poolFee;
        uint256 minProfit;
    }

    error Unauthorized();
    error InvalidCallback();
    error InsufficientProfit(uint256 actual, uint256 required);
    error TransferFailed();

    event LiquidationExecuted(
        address indexed borrower,
        address indexed collateralAsset,
        address indexed debtAsset,
        uint256 debtCovered,
        uint256 netProfit
    );

    modifier onlyOwner() {
        if (msg.sender != OWNER) revert Unauthorized();
        _;
    }

    constructor(address _pool) {
        OWNER = msg.sender;
        POOL = IPool(_pool);
    }

    /// @notice Entry point triggered by off-chain searcher when Multicall3 detects HF < 1.00.
    function executeFlashLiquidation(
        address collateralAsset,
        address debtAsset,
        address borrower,
        uint256 debtToCover,
        address swapRouter,
        uint24 poolFee,
        uint256 minProfit
    ) external onlyOwner {
        bytes memory params = abi.encode(
            LiqParams({
                collateralAsset: collateralAsset,
                borrower: borrower,
                swapRouter: swapRouter,
                poolFee: poolFee,
                minProfit: minProfit
            })
        );
        POOL.flashLoanSimple(address(this), debtAsset, debtToCover, params, 0);
    }

    /// @notice Aave V3 `IFlashLoanSimpleReceiver` callback.
    function executeOperation(
        address asset,
        uint256 amount,
        uint256 premium,
        address initiator,
        bytes calldata params
    ) external returns (bool) {
        if (msg.sender != address(POOL) || initiator != address(this)) {
            revert InvalidCallback();
        }

        LiqParams memory p = abi.decode(params, (LiqParams));
        uint256 debtBefore = IERC20(asset).balanceOf(address(this)) - amount;
        uint256 colBefore = IERC20(p.collateralAsset).balanceOf(address(this));

        // 1. Repay borrower's debt & seize discounted collateral
        _safeApprove(asset, address(POOL), amount);
        POOL.liquidationCall(p.collateralAsset, asset, p.borrower, amount, false);

        uint256 colSeized = IERC20(p.collateralAsset).balanceOf(address(this)) - colBefore;
        uint256 amountOwed = amount + premium;

        // 2. Swap seized collateral back to debt asset (unless collateral == debt asset)
        if (p.collateralAsset != asset && colSeized > 0) {
            _safeApprove(p.collateralAsset, p.swapRouter, colSeized);
            ISwapRouterV3(p.swapRouter).exactInputSingle(
                ISwapRouterV3.ExactInputSingleParams({
                    tokenIn: p.collateralAsset,
                    tokenOut: asset,
                    fee: p.poolFee,
                    recipient: address(this),
                    deadline: block.timestamp,
                    amountIn: colSeized,
                    amountOutMinimum: amountOwed + p.minProfit,
                    sqrtPriceLimitX96: 0
                })
            );
        }

        // 3. Enforce strict atomic profitability before repaying flash loan
        uint256 debtAfter = IERC20(asset).balanceOf(address(this));
        if (debtAfter < amountOwed + p.minProfit) {
            revert InsufficientProfit(debtAfter, amountOwed + p.minProfit);
        }

        uint256 netProfit = debtAfter - amountOwed - debtBefore;
        _safeApprove(asset, address(POOL), amountOwed);

        if (netProfit > 0) {
            if (!IERC20(asset).transfer(OWNER, netProfit)) revert TransferFailed();
        }

        emit LiquidationExecuted(p.borrower, p.collateralAsset, asset, amount, netProfit);
        return true;
    }

    /// @notice Recover any dust or stuck ERC-20 tokens.
    function rescueToken(address token) external onlyOwner {
        uint256 bal = IERC20(token).balanceOf(address(this));
        if (bal > 0) {
            if (!IERC20(token).transfer(OWNER, bal)) revert TransferFailed();
        }
    }

    function _safeApprove(address token, address spender, uint256 value) internal {
        // Reset to 0 first for non-standard ERC-20s like USDT0
        IERC20(token).approve(spender, 0);
        if (!IERC20(token).approve(spender, value)) revert TransferFailed();
    }
}
