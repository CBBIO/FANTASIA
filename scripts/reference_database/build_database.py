"""Load prepared GOA data into PostgreSQL and launch PIS embedding generation."""

import argparse
import csv
from hashlib import file_digest, md5
from inspect import getfile
from io import StringIO
from itertools import groupby, islice
import json
from pathlib import Path
import sqlite3

import yaml

from attach_sequences import TARGET
from filter_gpa import go_terms
from prepare import verify

ROOT = Path(__file__).resolve().parents[2]


def copy_rows(cursor, columns: str, rows) -> int:
    rows = iter(rows)
    count = 0
    while batch := list(islice(rows, 4096)):
        buffer = StringIO()
        csv.writer(buffer, lineterminator='\n').writerows(batch)
        buffer.seek(0)
        cursor.copy_expert(f'COPY {columns} FROM STDIN WITH (FORMAT CSV)', buffer)
        count += len(batch)
    return count


def load(config: dict, database: Path, ontology: Path) -> dict:
    import protein_information_system.sql.model.model  # noqa: F401
    from protein_information_system.sql.base.database_manager import DatabaseManager

    terms = go_terms(ontology)
    with sqlite3.connect(database.resolve().as_uri()+'?mode=ro', uri=True) as staged:
        missing = {go_id for go_id, in staged.execute('SELECT DISTINCT go_id FROM annotation')} - terms.keys()
        if missing:
            raise ValueError(f'Ontology missing {len(missing)} GO IDs, including {sorted(missing)[:10]}')
        expected = json.loads(staged.execute('SELECT data FROM sequence_source').fetchone()[0])
        engine = DatabaseManager(config).get_engine()
        try:
            with engine.begin() as connection, connection.connection.cursor() as dest:
                tables = ('sequence', 'protein', 'accession', 'go_terms', 'protein_go_term_annotation',
                          'sequence_embeddings')
                dest.execute(f"LOCK TABLE {', '.join(tables)} IN ACCESS EXCLUSIVE MODE")
                for table in tables:
                    dest.execute(f'SELECT EXISTS (SELECT 1 FROM {table})')
                    if dest.fetchone()[0]:
                        raise ValueError(f'Expected an empty PIS reference database, found rows in {table}')
                sequence_count = copy_rows(dest, 'sequence (id,sequence,sequence_hash)', (
                    (key, sequence, md5(sequence.encode()).hexdigest())
                    for key, sequence in staged.execute('SELECT id,sequence FROM sequence ORDER BY id')))
                protein_count = copy_rows(dest, 'protein (id,sequence_id,taxonomy_id)', staged.execute('''
                    SELECT p.accession,p.sequence_id,m.taxonomy_id FROM protein p
                    JOIN protein_metadata m ON p.accession=m.accession ORDER BY p.accession'''))
                copy_rows(dest, 'accession (code,protein_id,"primary")', (
                    (key, key, True) for key, in staged.execute('SELECT accession FROM protein')))
                copy_rows(dest, 'go_terms (go_id,category,description)', (
                    (go_id, terms[go_id][1], terms[go_id][0])
                    for go_id, in staged.execute('SELECT DISTINCT go_id FROM annotation ORDER BY go_id')))
                associations = staged.execute(f'''
                    SELECT p.accession,a.go_id,a.evidence
                    FROM (SELECT {TARGET} AS subject,go_id,evidence FROM annotation) a
                    JOIN protein p ON p.accession=a.subject
                    GROUP BY p.accession,a.go_id,a.evidence ORDER BY p.accession,a.go_id,a.evidence''')
                annotation_count = copy_rows(dest, 'protein_go_term_annotation (protein_id,go_id,evidence_code)', (
                    (*key, '|'.join(row[2] for row in entries))
                    for key, entries in groupby(associations, key=lambda row: row[:2])))
                if (sequence_count, protein_count) != (expected['unique_sequences'], expected['resolved']):
                    raise ValueError('Loaded metadata counts differ from the staging manifest')
                dest.execute("SELECT setval(pg_get_serial_sequence('sequence','id'),max(id)) FROM sequence")
        finally:
            engine.dispose()
    return {'sequences': sequence_count, 'proteins': protein_count, 'direct_annotations': annotation_count}


def run_pis(config: dict, release: dict, selected: list[str], work_dir: Path) -> dict:
    from sqlalchemy import text
    import torch
    import transformers

    import protein_information_system.sql.model.model  # noqa: F401
    from protein_information_system.operation.embedding.proccess.sequence.pooling import residue_mask
    from protein_information_system.operation.embedding.sequence_embedding import SequenceEmbeddingManager
    from protein_information_system.sql.base.database_manager import DatabaseManager
    from fantasia.src.embedder import SequenceEmbedder

    class ReferenceEmbeddingManager(SequenceEmbeddingManager):
        # Reuse FANTASIA's revision and ESM-C weight checks. PIS owns enqueue,
        # model inference, residue pooling and database writes.
        _sha256 = staticmethod(SequenceEmbedder._sha256)
        load_model = SequenceEmbedder.load_model

    models = {name: {**release['models'][name], 'enabled': True, 'batch_size': 1} for name in selected}
    esm_sdk = None
    if 'ESM3c' in models:
        import esm

        esm_sdk = esm.__version__
        expected_sdk = models['ESM3c']['esm_sdk_version']
        if esm_sdk != expected_sdk:
            raise ValueError(f'ESM3c release expects esm=={expected_sdk}; this environment has esm=={esm_sdk}')
    config = {**config, 'constants': str(ROOT / 'fantasia/constants.yaml'), 'delete_queues': False,
              'fail_on_task_errors': True, 'limit_execution': None,
              'embedding': {**config.get('embedding', {}), 'models': models, 'max_sequence_length': 0}}
    engine = DatabaseManager(config).get_engine()
    with engine.connect() as conn:
        total = conn.execute(text('SELECT count(*) FROM sequence')).scalar_one()
    engine.dispose()
    if not total:
        raise ValueError('Load the reference protein sequences into PIS before generating embeddings')
    manager = ReferenceEmbeddingManager(config)
    try:
        manager.start()
    finally:
        if manager.connection.is_open:
            manager.connection.close()
    engine = DatabaseManager(config).get_engine()
    with engine.connect() as conn:
        counts = conn.execute(text('''SELECT model.name, vector.layer_index, count(*)
            FROM sequence_embeddings vector JOIN sequence_embedding_type model ON model.id=vector.embedding_type_id
            GROUP BY model.name,vector.layer_index''')).all()
    engine.dispose()
    present = {(model, layer): int(count) for model,layer,count in counts}
    pooler = Path(getfile(residue_mask))
    with pooler.open('rb') as handle:
        pooler_checksum = file_digest(handle, 'sha256').hexdigest()
    report = {'sequences': total, 'intended_pis_revision': release['pis_revision'], 'esm_sdk_version': esm_sdk,
              'torch_version': torch.__version__, 'transformers_version': transformers.__version__,
              'pooler_source': str(pooler), 'pooler_sha256': pooler_checksum,
              'models': {model: {'revision': settings['revision'], 'layers': {
                  layer: {'stored': present.get((model, layer), 0), 'missing': total-present.get((model, layer), 0)}
                  for layer in settings['layer_index']}} for model, settings in models.items()}}
    with (work_dir / f"embedding-coverage-{'-'.join(selected)}.json").open('w') as handle:
        json.dump(report, handle, indent=2)
        handle.write('\n')
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True, help='Local PIS PostgreSQL and RabbitMQ configuration')
    parser.add_argument('--work-dir', type=Path, required=True)
    sub = parser.add_subparsers(dest='operation', required=True)
    loader = sub.add_parser('load', help='Load prepared metadata into an empty database')
    loader.add_argument('--inputs', type=Path, help='Directory containing the verified ontology')
    embedder = sub.add_parser('embed', help='Run the PIS sequence embedding manager')
    embedder.add_argument('--model', action='append', help='Model to run, repeatable. Default runs all models.')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    config.setdefault('log_path', str(args.work_dir / 'logs'))
    manifest = json.loads((args.work_dir / 'input-manifest.json').read_text())
    release = manifest['release']
    if args.operation == 'load':
        inputs = args.inputs or args.work_dir / 'inputs'
        ontology = inputs / release['ontology']
        verify(ontology, next(asset for asset in release['inputs'] if asset['name'] == ontology.name))
        result = load(config, args.work_dir / 'staging.sqlite', ontology)
    else:
        result = run_pis(config, release, args.model or list(release['models']), args.work_dir)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
