# Public repository rename

## Scope

The project owner renamed the GitHub repository to VisionModelBaselines and
authorized the public link cutover. This change updates the source repository
and its documentation. The project site and legacy Pages links are handled
through their separate deployment workflows.

## Evidence

- The old and new GitHub addresses resolve to the same repository ID. The new
  SSH remote returned the same main commit before the cutover.
- The README links point to the canonical project page, leaderboard, citation
  and CI workflow. The ranking guide points to the same leaderboard. The
  operating guide uses the default directory name of the renamed checkout.
- The tracked-file audit covered CLI and download examples, workflows, Git
  submodule URLs, archive templates, and documentation. The repository's
  remaining old-name references refer to historical records and existing
  private paths. The pinned upstream dependencies and anonymous reviewer
  template retain their existing paths and content.

## Verification

The identity, rankings, and checkout-layout tests fail against the previous
main documents and pass against the renamed versions. The review-archive test
also verifies that the public README can be replaced by the anonymous template.
