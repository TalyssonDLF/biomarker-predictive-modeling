# Data governance and safety

The repository is public. Never commit patient records, source documents, credentials, institution identifiers, restricted datasets, or potentially identifiable artifacts. Git ignore rules are a convenience, not a security boundary.

Before acquiring any real data: document purpose, legal basis, institutional authorization, applicable ethics review, data-use agreement, retention/deletion rules, and whether derivative models can be distributed or commercialized. Assess LGPD requirements and reidentification risk. Removing direct identifiers alone is not anonymization.

Future infrastructure must support encryption, tenant isolation, role-based access, audit records without raw patient data, provenance, access revocation, data residency and contractual controls. Never send restricted data to unapproved external APIs.

No clinical recommendation can be released from this prototype. A production safety layer must independently validate critical values using approved local protocols, fail closed on invalid or unsupported data, and undergo clinical and regulatory review. Future model changes require controlled validation rather than automatic deployment.

## Public NHANES exception for research only
The standalone NHANES adapter uses public-use NCHS files for statistical research under the CDC data user agreement. Do not identify or link respondents beyond permitted survey-file linkage. Downloads remain in ignored local storage or ephemeral CI; only aggregated metrics and file provenance are published. The public dashboard remains synthetic-only. Restricted clinical datasets still require separate permissions. Commercial use and clinical deployment are not authorized by this prototype.
