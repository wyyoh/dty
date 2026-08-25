# SACF-RL application protocol

## Canonical objects

`FileManifest`, `SuperBlockHeader`, `FragmentHeader`, `ConfigUpdate`, `ConfigAck`, `BlockReceipt`, and `TransferResult` use protocol version 2 and a canonical serialization. Parsers reject unknown versions, negative values, excessive lengths, inconsistent counts, duplicate conflicting fragments, and trailing data.

The authenticated associated data binds protocol version, file ID, superblock ID, fragment sequence and count, configuration version, compression ID, logical fragment size, application crypto profile, and key epoch. Transport security is declared separately and never appears in the per-block action space.

## Transfer sequence

1. Sender emits a manifest containing file size, superblock size, total block count, and source SHA-256.
2. At a block boundary the sender proposes `ConfigUpdate`; the receiver validates and acknowledges the version.
3. The sender compresses one independent block, fragments it, derives purpose-separated keys, protects fragments, and transmits canonical frames.
4. The receiver checks that the actual block header matches the accepted `ConfigUpdate`, authenticates before decrypting, reassembles the exact compressed length, decompresses, verifies block length, writes and flushes the plaintext.
5. The receiver emits a `BlockReceipt` containing the block/configuration identity, confirmed plaintext size and receiver processing time.
6. The sender samples TCP_INFO or QUIC recovery state, closes the measured transition and invokes the policy for the next block.
7. The final result compares destination size and SHA-256 with the manifest.

Retransmission reuses the previously produced ciphertext and nonce for the same immutable fragment. Re-encrypting different bytes under an old nonce is forbidden.
