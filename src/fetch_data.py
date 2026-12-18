"""Download the unmodified public GEO processed-count archive, with provenance."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE84nnn/GSE84133/suppl/GSE84133_RAW.tar'


def main():
    dest = ROOT / 'data/raw/GSE84133_RAW.tar'
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        part = dest.with_suffix('.part')
        urllib.request.urlretrieve(URL, part)
        part.replace(dest)
    metadata = {
        'accession': 'GSE84133', 'url': URL,
        'sha256': hashlib.sha256(dest.read_bytes()).hexdigest(),
        'bytes': dest.stat().st_size,
        'verified_at_utc': datetime.now(timezone.utc).isoformat(),
        'note': 'GEO RAW archive contains processed UMI count matrices, not FASTQ reads. Only four human matrices are analyzed.'
    }
    (ROOT / 'data/provenance.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
