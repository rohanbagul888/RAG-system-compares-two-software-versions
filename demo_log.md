# Demo Log

## Demo Setup

Command:

```bash
python scripts/run_demo.py
```

Profile used:

- Software: `AsterixAPI`
- Upgrade: `3.8 -> 4.0`
- Components: `auth`, `routing`, `background_jobs`
- APIs: `AuthMiddleware`, `Router.include_router`, `BackgroundTask`
- Frameworks: `StarLite`, `Pydantic`
- Deployment: `kubernetes`, `nginx`

## Sample Input 1

`What will actually break for our app if we upgrade now?`

### Baseline Output (excerpt)

- Generic release-note summary
- No user-specific prioritization

### Enhanced Output (excerpt)

- `[CRITICAL] BackgroundTask worker crashes after 4.0 rollout`
  - Fix: Replace dict-based task context with `TaskContext` dataclass.
- `[HIGH] Auth middleware signature changed`
  - Fix: Update callback to async `verify(request, scopes)`.
- `[MEDIUM] Router include_router now enforces explicit prefixes`
  - Fix: Add unique router prefixes and conflict tests.

Evidence included from release notes + migration guide + issue posts.

## Sample Input 2

`Do we need code changes for auth and background jobs?`

### Enhanced Behavior

- Retrieves auth signature change and background task breakage posts.
- Marks both as high impact for this profile due to direct API overlap.
- Produces concrete migration actions.

## Sample Input 3

`Any incidents from real users after upgrading to 4.0?`

### Enhanced Behavior

- Prioritizes `issue_post` and `forum_post` documents.
- Returns community-reported symptoms and linked fixes.

## Artifacts Produced

- Demo JSON output: `artifacts/demo_output.json`
- Evaluation JSON output: `artifacts/evaluation.json`

## Commentary

The enhanced pipeline better answers "do I care?" because it combines:

- profile-aware evidence ranking,
- source-aware reranking,
- impact classification,
- fix-first generation.

This makes upgrade decisions operational instead of descriptive.
