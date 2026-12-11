"""Stage direct positive UniProtKB GOA annotations, retaining ECO provenance."""

from collections import Counter, defaultdict
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import sqlite3

EVIDENCE = frozenset('EXP IDA IPI IMP IGI IEP TAS IC'.split())

NAMESPACES = {'biological_process': 'P', 'molecular_function': 'F', 'cellular_component': 'C'}
SCHEMA = '''
    CREATE TABLE annotation (
        accession TEXT NOT NULL, form TEXT NOT NULL, go_id TEXT NOT NULL,
        evidence TEXT NOT NULL, relation TEXT NOT NULL, reference TEXT NOT NULL,
        taxon TEXT NOT NULL, aspect TEXT NOT NULL, record TEXT NOT NULL,
        PRIMARY KEY (accession, form, go_id, evidence, reference, record)
    ) WITHOUT ROWID;
    CREATE TABLE manifest (data TEXT NOT NULL);
'''


def data_lines(path: Path):
    return (line.split('\t') for line in path.read_text().splitlines() if line and not line.startswith('#'))


def evidence_codes(defaults: Path, derived: Path) -> dict[str, frozenset[str]]:
    codes = defaultdict(set)
    for eco, code, *_ in data_lines(derived):
        codes[eco].add(code)
    for code, qualifier, eco in data_lines(defaults):
        if qualifier == 'Default':
            codes[eco] = {code}
    if not EVIDENCE.issubset({code for alternatives in codes.values() for code in alternatives}):
        raise ValueError('The supplied ECO maps do not cover the evidence filter')
    return {eco: frozenset(alternatives) for eco, alternatives in codes.items()}


def go_terms(obo: Path) -> dict[str, tuple[str, str]]:
    terms = {}
    for stanza in obo.read_text().split('\n[Term]\n')[1:]:
        fields = [line.partition(': ') for line in stanza.splitlines()]
        namespace = next((value for key, _, value in fields if key == 'namespace'), None)
        name = next((value for key, _, value in fields if key == 'name'), None)
        if namespace in NAMESPACES and name:
            for key, _, value in fields:
                if key in {'id', 'alt_id'} and value.startswith('GO:'):
                    terms[value] = (name, NAMESPACES[namespace])
    return terms


def stage(gpa: Path, database: Path, date: str, defaults: Path, derived: Path, ontology: Path) -> dict:
    mapping = evidence_codes(defaults, derived)
    aspects = {go_id: aspect for go_id, (_, aspect) in go_terms(ontology).items()}
    if not aspects:
        raise ValueError(f'No GO aspects found in {ontology}')
    with gpa.open('rb') as raw:
        checksum = file_digest(raw, 'sha256').hexdigest()
    with gzip.open(gpa, 'rt', encoding='utf-8') as source:
        headers = []
        line = next(source, '')
        while line.startswith(('!', 'gpa-version:')):
            headers.append(line.rstrip())
            line = next(source, '')
        if not any(row.lstrip('!') == 'gpa-version: 1.1' for row in headers):
            raise ValueError(f'Expected GPA 1.1: {headers}')
        if not any(row.partition(':')[2].strip().startswith(date) for row in headers if row.startswith('!Generated:')):
            raise ValueError(f'GPA header does not match {date}: {headers}')
        with database.open('xb'):
            pass
        stats = Counter()
        by_eco = Counter()
        unknown_eco = Counter()
        ambiguous_eco = Counter()
        unknown_go = Counter()
        batch = []
        with sqlite3.connect(database) as db:
            db.executescript(SCHEMA)
            while line:
                record = line.rstrip('\r\n')
                fields = record.split('\t')
                if len(fields) != 12:
                    raise ValueError(f'Malformed GPA record: {record[:160]}')
                stats['rows'] += 1
                if fields[0] == 'UniProtKB':
                    if 'NOT' in fields[2].split('|'):
                        stats['negative'] += 1
                    else:
                        eco = fields[5]
                        candidates = mapping.get(eco)
                        if not candidates:
                            unknown_eco[eco] += 1
                        elif candidates & EVIDENCE:
                            if len(candidates) != 1:
                                ambiguous_eco[eco] += 1
                            else:
                                code = next(iter(candidates))
                                go = fields[3]
                                aspect = aspects.get(go, '')
                                if not aspect:
                                    unknown_go[go] += 1
                                stats[code] += 1
                                by_eco[eco] += 1
                                accession = fields[1]
                                parent, _, suffix = accession.partition('-')
                                form = f'UniProtKB:{accession}' if suffix else ''
                                batch.append((parent, form, go, code, fields[2], fields[4], '', aspect, record))
                                if len(batch) == 20_000:
                                    db.executemany('INSERT OR IGNORE INTO annotation VALUES (?,?,?,?,?,?,?,?,?)', batch)
                                    batch.clear()
                if stats['rows'] % 5_000_000 == 0:
                    print(f"GPA: {stats['rows']:,} rows scanned, {sum(by_eco.values()):,} accepted", flush=True)
                line = next(source, '')
            db.executemany('INSERT OR IGNORE INTO annotation VALUES (?,?,?,?,?,?,?,?,?)', batch)
            stats['unique_rows'] = db.execute('SELECT count(*) FROM annotation').fetchone()[0]
            stats['canonical_accessions'] = db.execute('SELECT count(DISTINCT accession) FROM annotation').fetchone()[0]
            stats['isoform_rows'] = db.execute("SELECT count(*) FROM annotation WHERE form <> ''").fetchone()[0]
            input_hashes = {}
            for path in (defaults, derived, ontology):
                with path.open('rb') as raw:
                    input_hashes[str(path)] = file_digest(raw, 'sha256').hexdigest()
            manifest = {'gpa': str(gpa), 'sha256': checksum, 'headers': headers, 'counts': dict(stats),
                        'mapping_sha256': input_hashes, 'accepted_eco': dict(by_eco), 'unmapped_eco': dict(unknown_eco),
                        'ambiguous_eco': dict(ambiguous_eco), 'unresolved_go_aspects': dict(unknown_go)}
            if not stats['unique_rows']:
                raise ValueError('No eligible GOA rows found')
            db.execute('INSERT INTO manifest VALUES (?)', (json.dumps(manifest),))
    return manifest
