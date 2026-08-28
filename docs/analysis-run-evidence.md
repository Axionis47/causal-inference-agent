# Start Analysis and frozen evidence

Start Analysis creates a Run for the Question, dataset version, and applied Context Pack selected at launch. Its inspector shows those bindings and lets the owner open a bounded evidence record. The [Design harness](experiment-design-handoff.md) consumes the same Run-scoped evidence interface with its own reader purpose.

## Ownership

Chat supplies the authenticated conversation and its applied selection. Dataset and Context supply immutable version identities and reviewed evidence. The Analysis Run application owns the launch identity, pinned references, and launch event. It resolves later evidence reads from the saved Run.

## Launch and evidence handoff

The Analysis Run list supplies the current applied selection and its fingerprint. Start sends that fingerprint with the conversation and submission IDs. A first launch verifies the selection under the same conversation lock used by Chat Apply. The saved binding includes the pinned Question, versions, fingerprints, and the column roster count and digest.

The `selection-2` contract binds the question revision and full selection alongside the dataset, pack and capability scope. Start and Apply serialize under one conversation lock. A second edit cannot change a started Run, even when the text is identical. Old bindings still reopen against their original evidence. A new execution requires the reviewed handoff.

Design uses the same application port with its own reader purpose. It can page a frozen inventory, ask for the keys linked to one anchor, or request exact keys. An exact page distinguishes requested records from their referenced evidence. Each record has a content hash and byte length. Oversized records include the same hash and length on every fragment and return exact byte ranges. The page tells the reader separately whether scope is exhausted and whether delivery is complete. These flags describe retrieval. Design owns scientific judgments.

The JSON journal resumes from the last seen sequence. The first event records the atomic launch receipt. The source for the transport and field definitions is the [generated OpenAPI schema](../web/openapi.json).

## Edge cases

| Case | Required behavior |
| --- | --- |
| Start locks the conversation before Apply | Save the original revision in the Run. Applying a newer revision cannot change it. |
| Apply locks the conversation before Start | Reject the stale selection. Create neither a Run nor a launch event. |
| A launch response is lost, then Context is applied | An identical retry returns the original Run and event. Reusing the submission ID with different inputs conflicts. |
| The user navigates to another conversation while Start is pending | The saved Run belongs to the original conversation. A late response cannot redirect the new workspace. |
| Saving the launch event fails | Roll back the Run and event together so the same submission can be retried. |
| PostgreSQL returns timestamps in a different timezone | Serialize journal and Run timestamps in UTC so the launch and replay return the same representation. |
| The backend restarts after the applied revision changes | Open the original evidence value, qualifications, and source spans from the Run’s pinned revision. A key from the newer revision is outside the Run’s scope. |
| Another owner requests the Run or its evidence | Return the same unavailable response used for an unknown Run. |
| A cursor is reused with another reader purpose, Run, or query | Reject the cursor before returning evidence. A valid cursor continues the same frozen scope after restart. |
| Evidence exceeds one page or includes multibyte text | Return bounded, exact continuations with provenance. Report remaining evidence until its ranges have been delivered. |
| An empty or wildcard evidence request is submitted | Reject the request before expanding the scope. |
| An archived record or its source bytes cannot be verified | Report the frozen evidence as unavailable without substituting a newer revision or marking the evidence complete. |
| Two dataset versions have the same column display labels | Resolve columns by the stable identities of the pinned dataset version. |
| A column has reviewed statements and no recorded relationships | The column anchor still lists exact keys for its statements. |
| The table is wide | Bound requests and responses to 8,192 UTF-8 bytes, inventory and exact-key pages to 32 IDs or keys, and cursor tokens to 1,024 bytes. Verify full inventory at 20 and 200 columns and at 2,000 columns with test-only intake limits. |
| The workspace is narrow | Navigation wraps within the screen. The selected evidence remains readable and reachable by keyboard. |

## Verification

- Chromium opened the new workspace from Chat, started a Run, and displayed the reviewed relationship, qualifications, and exact Unicode source quote. After a conflicting revision was applied through Chat Apply and the API process was restarted, the saved Run and its deep link still reopened the original evidence.
- Chromium retried a dropped response after the server committed and reopened the same Run with one launch event. A separate delayed-response check preserved the user's navigation to Chat while the pending Run was saved.
- Chromium opened exact evidence using the keyboard and checked the workspace for horizontal overflow at 320, 390, 640, 768, and 1,100 pixels.
- The PostgreSQL tests exercise both observed lock orderings, duplicate and stale submissions, draft isolation, atomic rollback, owner and cursor isolation, and byte-for-byte reconstruction of oversized evidence. They enumerate the full inventory at each of the three test widths and check that dataset rows do not reach the inspector.
- A separate PostgreSQL and API check replayed the launch journal after restart, verified that SQL rejects changes to both saved records, and observed an unavailable response when the cited source was missing.

Evidence-only Runs end at `Evidence ready`. Design-authorized launches durably queue the Design stage. Both resolve evidence against the stored Context revision and deliver bounded pages to the inspector.
