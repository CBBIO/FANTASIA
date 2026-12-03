# Build a FANTASIA reference database

The build prepares GOA and UniProt inputs, loads protein metadata and direct annotations into the PIS PostgreSQL schema, and launches the PIS sequence embedding manager. PIS owns model inference, residue pooling and embedding inserts. The launcher reuses FANTASIA's checkpoint loading and weight verification. Build files go in `reference-builds/`, which Git ignores.

## Run the build

Use the FANTASIA Python environment, PostgreSQL with [pgvector](https://github.com/pgvector/pgvector), and RabbitMQ with its management plugin on a broker dedicated to the build. The November recipe expects the residue-only pooling implementation from [PIS PR 55](https://github.com/CBBIO/protein-information-system/pull/55) and `esm==3.2.3` for ESM-C. When using a PIS checkout for the fix, put it first on `PYTHONPATH`. Use an isolated environment for the recipe's SDK if your normal FANTASIA environment has a different version.

```bash
export PYTHONPATH=/path/to/protein-information-system:$PWD

recipe=scripts/reference_database/goa-2026-11.json
build=reference-builds/goa-2026-11
pis_config=/path/to/local-pis.yaml

poetry run python scripts/reference_database/prepare.py \
  --release "$recipe" --work-dir "$build"
poetry run python scripts/reference_database/build_database.py \
  --config "$pis_config" --work-dir "$build" load
poetry run python scripts/reference_database/build_database.py \
  --config "$pis_config" --work-dir "$build" embed
```

The local PIS YAML supplies `DB_USERNAME`, `DB_PASSWORD`, `DB_HOST`, `DB_PORT`, `DB_NAME`, and `rabbitmq_host`, `rabbitmq_user`, `rabbitmq_password` and `rabbitmq_port_http`. The PIS GPU workflow uses AMQP port 5672. `embedding.device` defaults to `cuda`. The launcher selects the recipe's layers, batch size 1 and full sequences. `embed --model Prot-T5` runs a single model. Repeat `--model` to select more than one. PIS skips already populated sequence/model/layer combinations on a retry. The `load` step requires an empty reference database and aborts if it finds existing reference rows.

To reuse a local copy of the exact inputs, pass `--inputs /path/to/inputs` to `prepare.py` and to `build_database.py ... load`. `prepare.py --download-only` fetches or verifies inputs without preparing the SQLite database. The release recipe pins digests, including for upstream URLs that advance to newer releases.

After checking `embedding-coverage-*.json`, use the PostgreSQL client for the server's major version to create and check the custom-format backup.

```bash
pg_dump --format=custom --no-owner --no-acl --dbname=YOUR_PIS_DB \
  --file="$build/fantasia-reference.backup"
pg_restore --list "$build/fantasia-reference.backup"
```

## Data and provenance

`prepare.py` verifies the downloads, keeps direct positive UniProtKB annotations whose mapped GO evidence code is one of `EXP`, `IDA`, `IPI`, `IMP`, `IGI`, `IEP`, `TAS` and `IC`, and joins the exact accessions to the release FASTA files. It writes the input manifest, including row counts, unmapped evidence and sequence resolution. The SQLite database retains the original GPA records, references and ECO identifiers. PIS stores the sequence, accession, primary taxon, GO term and accepted GO evidence codes. Each PIS embedding records its model, layer and shape. The recipe and coverage file record the checkpoint revisions.

The delivered November 2026 files were built with a temporary float32 vector store before loading PostgreSQL. That run remains the provenance of those files and of the float32 Lite lookup. The build in this directory uses PIS to write embeddings directly as `HALFVEC` and produces the PostgreSQL reference. Keep the archived float32 vectors and associated files when reproducing the November Lite export.
