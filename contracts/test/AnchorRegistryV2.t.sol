// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import {Test} from "forge-std/Test.sol";
import {AnchorRegistry} from "../src/AnchorRegistry.sol";
import {AnchorRegistryV2} from "../src/AnchorRegistryV2.sol";

/// Covers the three properties v2 claims (no backfilling, no same-execution
/// equivocation, fork-evidence) and the one it does not (a withheld fork is
/// invisible on chain). The last test exists to pin that limit as tested
/// behaviour, so the paper's Section 3.4 claim stays honest if the contract
/// changes later.
contract AnchorRegistryV2Test is Test {
    AnchorRegistryV2 registry;

    bytes32 constant IN = keccak256("input");
    bytes32 constant OUT = keccak256("output");
    bytes32 constant CTX = keccak256("context");
    bytes32 constant POLICY = keccak256("policy");
    bytes32 constant EXEC = keccak256("exec-1");

    function setUp() public {
        registry = new AnchorRegistryV2();
    }

    function _anchorFirst() internal returns (bytes32 linkHash) {
        return registry.anchor(keccak256("c1"), IN, OUT, CTX, POLICY, EXEC, bytes32(0), 1);
    }

    function test_FirstAnchorStartsChainFromZero() public {
        bytes32 linkHash = _anchorFirst();
        assertEq(registry.head(address(this)), linkHash);
        assertEq(registry.getCommitment(keccak256("c1")).policyDigest, POLICY);
        assertTrue(registry.execCommitted(address(this), EXEC));
    }

    function test_SecondAnchorExtendsHead() public {
        bytes32 first = _anchorFirst();
        bytes32 second =
            registry.anchor(keccak256("c2"), IN, OUT, CTX, POLICY, keccak256("exec-2"), first, 2);
        assertEq(registry.head(address(this)), second);
        assertEq(registry.getCommitment(keccak256("c2")).prevCommitmentHash, first);
    }

    /// The rule v1 lacked: a second claim about the same stage execution is
    /// rejected on identity, not merely reordered.
    function test_RevertsOnSecondClaimForSameExecution() public {
        bytes32 first = _anchorFirst();
        vm.expectRevert(
            abi.encodeWithSelector(
                AnchorRegistryV2.ExecutionAlreadyCommitted.selector, address(this), EXEC
            )
        );
        registry.anchor(keccak256("c2"), IN, keccak256("different-output"), CTX, POLICY, EXEC, first, 2);
    }

    function test_RevertsWhenSequenceDoesNotIncrease() public {
        bytes32 first = _anchorFirst();
        vm.expectRevert(
            abi.encodeWithSelector(
                AnchorRegistryV2.SequenceNotMonotonic.selector, address(this), uint64(1), uint64(1)
            )
        );
        registry.anchor(keccak256("c2"), IN, OUT, CTX, POLICY, keccak256("exec-2"), first, 1);
    }

    /// Reordered or replayed submission: a commitment that does not extend the
    /// recorder's current head is refused even when its sequence number is fine.
    function test_RevertsWhenChainNotExtended() public {
        bytes32 first = _anchorFirst();
        vm.expectRevert(
            abi.encodeWithSelector(
                AnchorRegistryV2.ChainNotExtended.selector, address(this), first, bytes32(0)
            )
        );
        registry.anchor(keccak256("c2"), IN, OUT, CTX, POLICY, keccak256("exec-2"), bytes32(0), 2);
    }

    /// Two branches from one head differ in linkHash, which is what makes a
    /// revealed fork attributable. Only one of them can ever land on chain;
    /// the evidence value is off-chain, held by whoever has both signatures.
    function test_ForkBranchesProduceDistinctLinkHashes() public {
        bytes32 first = _anchorFirst();
        bytes32 branchA = registry.anchor(
            keccak256("c2a"), IN, keccak256("answer-a"), CTX, POLICY, keccak256("exec-2"), first, 2
        );

        AnchorRegistryV2 fresh = new AnchorRegistryV2();
        fresh.anchor(keccak256("c1"), IN, OUT, CTX, POLICY, EXEC, bytes32(0), 1);
        bytes32 branchB = fresh.anchor(
            keccak256("c2b"), IN, keccak256("answer-b"), CTX, POLICY, keccak256("exec-2"), first, 2
        );

        assertTrue(branchA != branchB);
    }

    /// The stated limit: withholding one branch leaves the chain internally
    /// consistent, so nothing on chain reveals that a second branch was signed.
    function test_WithheldForkIsUndetectableOnChain() public {
        bytes32 first = _anchorFirst();
        bytes32 revealed =
            registry.anchor(keccak256("c2a"), IN, keccak256("answer-a"), CTX, POLICY, keccak256("exec-2"), first, 2);

        assertEq(registry.getCommitment(keccak256("c2b")).anchoredAt, 0);
        assertEq(registry.head(address(this)), revealed);
    }

    /// Measures what the added fields cost, for the v1-vs-v2 delta reported
    /// alongside the overhead numbers.
    function test_GasDeltaAgainstV1() public {
        AnchorRegistry v1 = new AnchorRegistry();

        uint256 before1 = gasleft();
        v1.anchor(keccak256("c1"), IN, OUT, CTX, 1);
        uint256 v1Gas = before1 - gasleft();

        uint256 before2 = gasleft();
        registry.anchor(keccak256("c1"), IN, OUT, CTX, POLICY, EXEC, bytes32(0), 1);
        uint256 v2Gas = before2 - gasleft();

        emit log_named_uint("v1 anchor gas", v1Gas);
        emit log_named_uint("v2 anchor gas", v2Gas);
        emit log_named_uint("delta", v2Gas - v1Gas);
        assertGt(v2Gas, v1Gas);
    }
}
