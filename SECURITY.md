# Security and private data

Report sensitive findings privately to the repository maintainer. Avoid posting working credentials, private endpoints or unredacted logs in public issues.

Keep local configuration in the ignored `configs/local.env` file. Use your credential manager for tokens. Review scripts and upstream revisions before running commands with `--execute`.

Runtime checks compare device identifiers locally to verify that trials use the same allocation. Files under `runs/` and `artifacts/` may contain these identifiers, absolute paths, commands, prompts or detailed logs. Share only reviewed summaries. Check staged changes and the Git author address before publishing.
