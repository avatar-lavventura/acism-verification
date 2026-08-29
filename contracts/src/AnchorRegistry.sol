// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// Anchors a content-addressed commitment for one Compound AI stage
/// execution: digests of its inputs, outputs, and execution context, signed
/// and sequenced by the node that recorded it. Modeled on the anchor
/// pattern in the ebloc-broker repo's research_certificate/contracts/
/// ResearchCertificate.sol, not on the eBlocBroker.sol job-marketplace
/// contract, which solves a different problem.
///
/// A commitment does not assert the executing node was honest. It only
/// fixes, immutably and publicly, what that node claimed at dispatch time,
/// before the underlying data path could discard or relocate the
/// intermediate result. Soundness against a lying recorder is enforced
/// separately, off-chain, by the challenge-triggered re-execution quorum;
/// this contract is the append-only record that quorum checks against.
contract AnchorRegistry {
    struct Commitment {
        bytes32 inputDigest;
        bytes32 outputDigest;
        bytes32 contextDigest;
        address recorder;
        uint64 localSeq;
        uint64 anchoredAt;
    }

    /// commitmentId => commitment. commitmentId is left to the caller
    /// (e.g. keccak256(recorder, localSeq)) so a recorder can compute it
    /// offline before a partition-delayed anchor call goes through.
    mapping(bytes32 => Commitment) public commitments;

    /// recorder => highest localSeq anchored so far. Anchoring a
    /// commitment whose localSeq does not exceed this value reverts,
    /// which bounds the equivocation window a delayed anchor can open:
    /// a recorder cannot anchor two different commitments under the same
    /// sequence number once one of them has landed on chain.
    mapping(address => uint64) public lastSeq;

    event CommitmentAnchored(
        bytes32 indexed commitmentId,
        address indexed recorder,
        uint64 localSeq,
        bytes32 inputDigest,
        bytes32 outputDigest,
        bytes32 contextDigest
    );

    error AlreadyAnchored(bytes32 commitmentId);
    error SequenceNotMonotonic(address recorder, uint64 lastSeq, uint64 attempted);

    /// Anchors one stage commitment. Reverts if this commitmentId was
    /// already used, or if localSeq does not strictly increase over this
    /// recorder's last anchored sequence number, msg.sender is trusted
    /// here only as the anchoring party, not as an attestation that the
    /// underlying computation was correct.
    function anchor(
        bytes32 commitmentId,
        bytes32 inputDigest,
        bytes32 outputDigest,
        bytes32 contextDigest,
        uint64 localSeq
    ) external {
        if (commitments[commitmentId].anchoredAt != 0) {
            revert AlreadyAnchored(commitmentId);
        }
        uint64 prev = lastSeq[msg.sender];
        if (localSeq <= prev) {
            revert SequenceNotMonotonic(msg.sender, prev, localSeq);
        }

        commitments[commitmentId] = Commitment({
            inputDigest: inputDigest,
            outputDigest: outputDigest,
            contextDigest: contextDigest,
            recorder: msg.sender,
            localSeq: localSeq,
            anchoredAt: uint64(block.timestamp)
        });
        lastSeq[msg.sender] = localSeq;

        emit CommitmentAnchored(
            commitmentId,
            msg.sender,
            localSeq,
            inputDigest,
            outputDigest,
            contextDigest
        );
    }

    function getCommitment(bytes32 commitmentId) external view returns (Commitment memory) {
        return commitments[commitmentId];
    }
}
