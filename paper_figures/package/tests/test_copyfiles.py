import os
from paper_figures.package import copyfiles as C

def test_copy_skip_and_resume(tmp_path):
    s = tmp_path / 'src dir' / 'a.bin'; s.parent.mkdir(); s.write_bytes(b'x' * 1000); d = tmp_path / 'dst dir' / 'm' / 'a.bin'
    n, h = C.copy_one(str(s), str(d)); assert n == 1000 and d.read_bytes() == s.read_bytes() and h == C.sha256(str(s))
    t = os.path.getmtime(d); os.utime(d, (t - 50, t - 50)); C.copy_one(str(s), str(d)); assert os.path.getmtime(d) == t - 50   # skipped
    d.write_bytes(b'x' * 10); (d.parent / 'a.bin.part').write_bytes(b'junk')                          # truncated + stale part
    C.copy_one(str(s), str(d)); assert d.read_bytes() == s.read_bytes() and not (d.parent / 'a.bin.part').exists()
    assert s.read_bytes() == b'x' * 1000                                                              # source untouched

def test_same_size_wrong_content_is_recopied(tmp_path):
    s = tmp_path / 'a.bin'; s.write_bytes(b'abc'); d = tmp_path / 'out' / 'a.bin'; d.parent.mkdir(); d.write_bytes(b'xyz')
    C.copy_one(str(s), str(d)); assert d.read_bytes() == b'abc'

def test_verify(tmp_path):
    r = tmp_path / 'paper_data'; (r / 'mouse').mkdir(parents=True); (r / 'cache').mkdir()
    (r / 'mouse' / 'a.bin').write_bytes(b'abc'); (r / 'mouse' / '._a.bin').write_bytes(b'z'); (r / '.DS_Store').write_bytes(b'z')
    (r / 'cache' / 'new_from_a_run.csv').write_text('1')
    C.write_manifest(str(r), [{'path': 'mouse/a.bin', 'bytes': 3, 'sha256': C.sha256(str(r / 'mouse' / 'a.bin')), 'source': '/s/a.bin', 'figures': 'figure_2'},
                              {'path': 'mouse/b.bin', 'bytes': 1, 'sha256': 'x', 'source': '/s/b.bin', 'figures': ''}])
    assert C.verify(str(r)) == ['missing: mouse/b.bin']
    (r / 'mouse' / 'b.bin').write_bytes(b'q'); (r / 'mouse' / 'stray.bin').write_bytes(b'q')
    assert sorted(C.verify(str(r))) == ['checksum: mouse/b.bin', 'unlisted: mouse/stray.bin']
    (r / 'mouse' / 'a.bin').write_bytes(b'abcd'); assert 'size: mouse/a.bin' in C.verify(str(r), quick=True)
    assert C.read_manifest(str(r))[0]['figures'] == 'figure_2' and C.read_manifest(str(r))[0]['bytes'] == 3
