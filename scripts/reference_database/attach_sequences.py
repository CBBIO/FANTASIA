"""Join staged GOA annotations to local FASTA snapshots by exact accession."""

import gzip
import json
from pathlib import Path
import re
import sqlite3

from Bio.SeqIO.FastaIO import SimpleFastaParser

TARGET = "CASE WHEN form='' THEN accession ELSE replace(form,'UniProtKB:','') END"
TAXON = re.compile(r'(?:^|\s)OX=(\d+)(?:\s|$)')


def attach(database: Path, snapshots: list[Path], release: str) -> dict:
    with sqlite3.connect(database) as db:
        if not db.execute('SELECT count(*) FROM manifest').fetchone()[0]:
            raise ValueError('The staged GOA data is incomplete')
        wanted = {row[0] for row in db.execute(f'SELECT DISTINCT {TARGET} FROM annotation')}
        db.executescript('''
            CREATE TABLE IF NOT EXISTS sequence (id INTEGER PRIMARY KEY, sequence TEXT UNIQUE NOT NULL);
            CREATE TABLE IF NOT EXISTS protein (accession TEXT PRIMARY KEY, sequence_id INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS protein_metadata (accession TEXT PRIMARY KEY, taxonomy_id TEXT, subset TEXT);
            CREATE TABLE IF NOT EXISTS sequence_source (data TEXT NOT NULL);
        ''')
        existing = dict(db.execute('SELECT accession,sequence FROM protein JOIN sequence ON sequence_id=id'))
        needed = wanted - existing.keys()
        for path in snapshots:
            opener = gzip.open if path.suffix == '.gz' else open
            found = 0
            with opener(path, 'rt', encoding='utf-8') as handle, db:
                for title, sequence in SimpleFastaParser(handle):
                    token = title.split(maxsplit=1)[0]
                    prefix = token.split('|')
                    accession = prefix[1] if len(prefix) >= 3 else token
                    if accession not in wanted:
                        continue
                    taxon = TAXON.search(title)
                    db.execute('INSERT OR IGNORE INTO protein_metadata VALUES (?,?,?)',
                               (accession, taxon[1] if taxon else None, prefix[0] if len(prefix) >= 3 else None))
                    sequence = sequence.upper()
                    if accession in existing:
                        if existing[accession] != sequence:
                            raise ValueError(f'Conflicting sequences for {accession}')
                        continue
                    db.execute('INSERT OR IGNORE INTO sequence (sequence) VALUES (?)', (sequence,))
                    db.execute('INSERT INTO protein SELECT ?,id FROM sequence WHERE sequence=?', (accession, sequence))
                    existing[accession] = sequence
                    needed.remove(accession)
                    found += 1
            print(f'{path.name}: {found} resolved; {len(needed)} unresolved', flush=True)
        manifest = {'release': release, 'files': [str(path) for path in snapshots], 'targets': len(wanted),
                    'resolved': len(wanted) - len(needed), 'missing': sorted(needed),
                    'unique_sequences': db.execute('SELECT count(*) FROM sequence').fetchone()[0],
                    'by_subset': dict(db.execute('SELECT subset,count(*) FROM protein_metadata GROUP BY subset')),
                    'missing_taxa': [row[0] for row in db.execute('''SELECT accession FROM protein_metadata
                        WHERE taxonomy_id IS NULL ORDER BY accession''')]}
        with db:
            db.execute('DELETE FROM sequence_source')
            db.execute('INSERT INTO sequence_source VALUES (?)', (json.dumps(manifest),))
        return manifest
