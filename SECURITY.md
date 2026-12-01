# Security and privacy

## Supported versions

Security fixes go to the latest 1.x release. Earlier 0.x releases are not
supported.

| Version | Supported |
| --- | --- |
| 1.x | yes |
| <1.0 | no |

## Reporting

Report vulnerabilities privately through GitHub security advisories:
<https://github.com/hunterschep/TAME-MT/security/advisories/new>. Do not open a
public issue. Include the version, platform, and a minimal reproduction.

## Trust model

TAME-MT runs locally and never uses the network.

Reading a cache checks its whole contents, including its checksum.

Opening an index checks only its header and section sizes, so large files open
quickly. **Opening does not check the section checksums.** A damaged index can open and
give wrong results. Searching it never reads outside the file. Run
`tame-mt index verify` to check every byte.

Neither check proves who made a file, because files are not signed. Do not let another
program change an index while TAME-MT has it open. That can give wrong results or crash
the process.

Indexes, caches, and `--tm-out` files can contain training text, including
community-controlled text. The JSON report and `--segments-out` diagnostics do
not contain corpus text. Get permission before sharing a file that may contain
training text, and delete files you no longer need.

Treat files from other people as untrusted. Rebuild from training text you trust
when you can.
