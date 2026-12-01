# Azure Guide

How the project's Azure resources are set up, how to reach them, and who creates what next. Status as of 2026-11-14. Data model and business rules stay in `docs/design.md`; this file covers the cloud side only.

## 1. Resources

All resources are in the **Azure for Students** subscription (`adb222db-00d9-4a91-b764-7f70656ce063`, Northeastern tenant), resource group **`rg-agentic-hiring`**.

| Resource | Type | Region | Settings | Status |
|---|---|---|---|---|
| `cosmos-agentic-hiring-nosql` | Cosmos DB for NoSQL | West US | Provisioned throughput, **free tier on** (1000 RU/s + 25 GB free), total account throughput limited to 1000 RU/s, vector search and full-text search enabled | Database `jobmarket` with six containers, full load 2026-11-24 (S7, section 5) |
| `cosmos-agentic-hiring-graph` | Cosmos DB for Apache Gremlin | West US | **Serverless** (pay per request; free tier is not available for serverless, and only one free-tier account is allowed per subscription) | Database `jobmarket`, graph `skill_graph`, partition key `/pk`; full load 2026-11-25 (`graph/README.md`) |
| `aoai-agentic-hiring` | Azure OpenAI | North Central US | Standard S0 | Deployments below |
| `stagentichiring` | Storage account (StorageV2) | West US | Standard, LRS, Hot; key access on, anonymous access off, Defender off; soft delete 7 days for blobs and containers | Container `pipeline-state`: state the daily workflow downloads at the start and uploads at the end (below) |
| `budget-agentic-hiring` | Cost Management budget | — | US$25 per month, alerts at 50 / 80 / 100 % | Active |

Azure OpenAI deployments:

| Deployment | Model | Type | Rate limit | Retires |
|---|---|---|---|---|
| `text-embedding-3-small` | text-embedding-3-small v1 | GlobalStandard | 1M tokens/min | 2028-02-09 |
| `gpt-5-mini` | gpt-5-mini 2025-08-07 | GlobalStandard | 1M tokens/min | 2027-07-13 |

The rate limit is the deployment's capacity (`sku.capacity`, in thousands of tokens per minute), set within the subscription's quota per model and region. Capacity is free: billing is per token. Both deployments were first created at 150K and 200K, and the full embedding run hit constant HTTP 429s at 150K; on 2026-11-17 both were raised to the full quota of 1M (the North Central US GlobalStandard quota for each model is 1000). Check the quota before sizing a deployment:

```bash
az cognitiveservices usage list -l northcentralus \
  --query "[?contains(name.value,'<model>')].{name:name.value, used:currentValue, limit:limit}" -o table
```

To change a deployment's capacity, run `az cognitiveservices account deployment create` again with the same `--deployment-name`, model and version and a new `--sku-capacity`; it updates the deployment in place, and running clients pick up the new limit without a restart.

**Change from the P2 design: the chat model is `gpt-5-mini`, not `gpt-4o-mini`.** Azure no longer accepts new gpt-4o-mini deployments (`ServiceModelDeprecating`), the student subscription has no quota for gpt-5.4-mini, and o3-mini / o4-mini retire on 2026-11-19. gpt-5-mini has no Batch deployment type in this region, so LLM seniority uses normal parallel calls instead of the Batch API. It is a reasoning model: calls use `max_completion_tokens` and `reasoning_effort` (no `temperature`).

## 2. Access

Both members have access: Ruoxuan is Owner of the subscription, Sisi is **Contributor** on `rg-agentic-hiring` (create and manage resources, read keys; cannot change access).

To find everything:

1. Sign in at https://portal.azure.com with the Northeastern account.
2. If the subscription filter hides it, open the gear icon → **Directories + subscriptions** and tick **Azure for Students**.
3. Search **Resource groups** → `rg-agentic-hiring`. All resources above are listed there.
4. Keys: open a resource → **Settings → Keys** (Cosmos) or **Resource Management → Keys and Endpoint** (Azure OpenAI).
5. Azure OpenAI deployments: resource → **Go to Foundry portal** → Deployments, or the CLI command in section 3. Do not accept the Foundry prompt to "Create a project": it creates an extra resource in a region the policy blocks, and we do not need one.

## 3. Northeastern policies and pitfalls

- **Allowed regions only:** `westus`, `northcentralus`, `francecentral`, `norwayeast`, `belgiumcentral`. Anything else (e.g. East US 2, West US 3) is denied with `RequestDisallowedByPolicy`.
- **Required tags** (`nuroot-tagging-initiative`) on every new resource: `Owner` = your Northeastern email, `IaC managed` = `false`. `Cost Center` may be empty on a resource group and can be left out on resources. Databases and containers inside an account need no tags.
- **Check the result, not the form.** "Validation passed" does not mean created: a policy can still deny the create. Confirm with the notification bell or **Activity log**.
- **Cloud Shell defaults to the wrong subscription** ("SPS Shared Services"), which shows up as `AuthorizationFailed`. Run this first in every Cloud Shell session:

  ```bash
  az account set --subscription adb222db-00d9-4a91-b764-7f70656ce063
  az cognitiveservices account deployment list -g rg-agentic-hiring -n aoai-agentic-hiring -o table
  ```

- A `deployIfNotExists` policy modifies new Cosmos accounts after creation. Checked on both accounts: key authentication and key-based database/container creation stay enabled, public network access is on with no IP rules.
- Creating the Gremlin database in the portal's Data Explorer failed with a generic error; the Azure CLI worked (`az cosmosdb gremlin database create` / `az cosmosdb gremlin graph create`). If Data Explorer fails, use the CLI or the Python SDK.

## 4. Secrets

| Variable | Used by | Source |
|---|---|---|
| `HF_TOKEN` | pipeline | Hugging Face read token |
| `COSMOS_ENDPOINT`, `COSMOS_KEY` | pipeline, app | `cosmos-agentic-hiring-nosql` → Keys (URI, read-write primary key) |
| `GREMLIN_ENDPOINT`, `GREMLIN_KEY` | graph, app | `cosmos-agentic-hiring-graph` → Keys (Gremlin endpoint `wss://…:443/`, primary key) |
| `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_KEY` | AI services, agent | `aoai-agentic-hiring` → Keys and Endpoint |
| `AZURE_STORAGE_CONNECTION_STRING` | daily workflow (pipeline state) | `stagentichiring` → Access keys → key1 connection string |

- Local runs read `.env` (git-ignored; copy `.env.example`). GitHub Actions reads **repository Actions secrets** with the same names (Settings → Secrets and variables → Actions); all of them are added.
- **Pipeline state for the daily workflow** (`stagentichiring` / `pipeline-state`, same paths as under `data/`): `staging.duckdb`, `load_state/` (S7), `exchange/` (contract files, incl. the S5 outputs) and `graph_state/` (graph load). Every run downloads them first (`python -m etl.state pull`) and uploads them at the end (`python -m etl.state push`), replacing the old copies (soft delete keeps the previous one for 7 days); one run at a time (`concurrency` in `.github/workflows/daily.yml`). Seeded once from the laptops: `exchange/` and `graph_state/` by Ruoxuan (2026-11-25), `staging.duckdb` and `load_state/` by Sisi (2026-11-26). After that only the workflow writes the pipeline outputs and the graph.
  - Upload rules (`etl/state.py`): only files whose MD5 differs from the blob are sent; each file is checked first (Parquet metadata readable, DuckDB opens) and a file that fails is not uploaded, so the blob keeps the last good copy; nothing is ever deleted from the container; `exchange/versions/` is not synced. The state is uploaded after a failed step too, because every stage resumes and `load_state/` / `graph_state/` record what is already in Cosmos DB: dropping them would write those documents again. A failed download uploads nothing.
  - Which files and folders count as state: `azure.state_*` in `config/settings.yaml`.
- Non-secret names (deployments, databases, API version) live in `config/settings.yaml` under `ai` and `azure`.

## 5. Who creates what, and in which order

Accounts and model deployments are done. Inside the accounts, each owner creates the objects their own code writes to (`AGENTS.md`, P2.5 plan):

| Object | Owner | When |
|---|---|---|
| NoSQL database `jobmarket` and its 6 containers | Sisi | Done 2026-11-24 (`python -m etl.load --setup`) |
| Gremlin database `jobmarket`, graph `skill_graph` | Ruoxuan | Done |
| Embeddings, LLM seniority (`data/exchange/` Parquet, `docs/data_contract.md`) | Ruoxuan | Sample data now; full run after `cleaned_postings.parquet` exists |
| Graph vertices and edges files | Sisi | After S6 aggregates |
| Graph load into `skill_graph` | Ruoxuan | After the vertices and edges files exist |

Order of the data flow:

1. Sisi creates the NoSQL database and containers (settings below) and tests with a small sample in the real containers (`--sample-jobs 500`). The Cosmos DB Emulator was not used: the Linux / Docker emulator (vNext) supports vector search but not full-text search or hybrid (RRF) queries.
2. Ruoxuan writes `embeddings.parquet` and `llm_seniority.parquet` (from `needs_llm_seniority.parquet`); S6 merges the LLM level into the seniority.
3. Sisi writes complete `jobs` documents, embedding included, in one pass (writing the embedding later would double the RU); a posting without an embedding yet waits for the next run.
4. Sisi writes `graph_vertices.parquet` / `graph_edges.parquet`; Ruoxuan loads them into Gremlin.

### NoSQL database and containers

Containers and their partition keys are in `docs/design.md` section 5. Points that matter on Azure:

- **Stay within 1000 RU/s in total, or the account stops being free.** The account limit is set to 1000 RU/s, so a create that goes over is rejected instead of billed. Split (changed 2026-11-25 after the S7 load):
  - `jobs`: **dedicated 600 RU/s** (was 400; largest container; vector and full-text indexes). On the full data a hybrid search costs about 180–380 RU (2026-11-26, both of us; queries in the first minutes after the full-text rebuild reached 100% cost 600–1,700 RU, which did not last), so several searches in one agent turn could be throttled (HTTP 429) at 400 RU/s. Writes are capped by the diskANN insert at about 3 jobs/s, so the extra RU/s helps searches, not loads.
  - database `jobmarket`: **shared 400 RU/s** (was 600) for `companies`, `skills`, `skill_categories`, `skill_trends`, `category_trends` (created without their own throughput). Their reads cost a few RU; the daily trend writes run up to 1.5× slower, which is fine for the unattended workflow.
  - This also avoids depending on vector indexes in a shared-throughput container, which earlier versions of Cosmos DB did not support.
- **`jobs` must be created with its vector embedding policy, full-text policy and indexing policy in the same create call.** The vector embedding policy cannot be changed later; a mistake means deleting and recreating the container. Settings: `/embedding`, float32, 1536 dimensions, cosine, `diskANN` index; full-text paths `/description_text` and `/title` (`en-US`) with a full-text index on each (title keywords matter for postings without a description: the pilot found "Java /J2EE Developer" at rank 6 with `/title`, 8–10 without; `agent.SEARCH_FULLTEXT_FIELDS`); `/embedding/*` excluded from the range index (`docs/design.md` section 5).
- `create_database_if_not_exists` / `create_container_if_not_exists` with the account key work on this account (no policy blocks them). Azure adds diskANN defaults to the vector index (product quantization 96 bytes, `indexingSearchListSize` 100).
- The full-text indexes can be removed and added back later with `replace_container` (the full-text and vector policies stay); Cosmos rebuilds them in the background. The vector embedding policy itself cannot be changed.
- **Write cost (measured 2026-11-24, one document at a time):** the first write of a job with a description costs about 370–485 RU, mostly for the full-text index (about 0.06 RU per character); without the full-text indexes about 70–130 RU. A rewrite costs about 100–115 RU and a patch the same, so a daily `last_seen_date` update of every open posting is not affordable (`docs/design.md` section 5). Deleting a job with a description costs about as much as its first write (the full-text index again).
- **Write speed:** `jobs` takes about 3 documents per second whatever the concurrency (the diskANN insert, one physical partition), about 210 RU/s at 400 RU/s provisioned. The initial load (74,468 jobs) therefore ran with the full-text indexes removed: 7 h 11 min (73,968 jobs written, 5.25M RU, about 71 RU per job), instead of about 18 hours with them; the indexes were then added back and rebuilt in the background in 4 h 51 min (`README.md`, "Load (S7)"). Daily runs write only new and changed postings and keep the indexes.
- A hybrid search query costs about 110–150 RU on the 500-document sample and about 180–380 RU on the full data (74,468 jobs), which is why `jobs` has 600 RU/s (split above).
- Point operations by id fail for encoded Workday ids (HTTP 401, the `%2F` in the URL); use queries or transactional batches (`docs/design.md` section 5).

## 6. Verified

On 2026-11-14, from a local Python 3.12 environment with `.env`:

- NoSQL: connected to `cosmos-agentic-hiring-nosql` (West US, no databases yet); CLI confirms free tier and the `EnableNoSQLVectorSearch` and `EnableNoSQLFullTextSearchPreviewFeatures` capabilities.
- Gremlin: added, read and dropped a test vertex in `skill_graph` (`gremlinpython`, GraphSON v2 serializer, username `/dbs/jobmarket/colls/skill_graph`); the graph is empty again.
- Azure OpenAI: `text-embedding-3-small` returned a 1536-dimension vector; `gpt-5-mini` returned valid JSON for a years-of-experience prompt (`api_version` 2024-10-21).

## 7. Cost

Credit: US$100 for 12 months (Azure for Students; balance in the portal's **Education** hub). Expected spend stays far below it: NoSQL free, Gremlin serverless and Azure OpenAI pay per use (embeddings and seniority a few dollars). Do not add databases or containers with extra throughput, and delete any test resources created outside `rg-agentic-hiring`.
