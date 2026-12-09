import polars as pl

from bess.input import intraday as I


def test_parse_both_formats(tmp_path, monkeypatch):
    monkeypatch.setattr(I, "RAW", tmp_path / "raw")
    monkeypatch.setattr(I, "OUT", tmp_path / "out")
    I.RAW.mkdir()
    (I.RAW / "id_aep_2025-06.csv").write_text(
        "Datum von;(Uhrzeit) von;Zeitzone;(Uhrzeit) bis;Zeitzone;ID AEP in EUR/MWh\n"
        "2025-06-01;00:00;UTC;00:15;UTC;61,18\n2025-06-01;00:15;UTC;00:30;UTC;-1.063,14\n", encoding="utf-8")
    (I.RAW / "rebap_2025-06.csv").write_text(
        "Datum;Zeitzone;von;bis;Datenkategorie;Datentyp;Einheit;reBAP unterdeckt;reBAP ueberdeckt\n"
        "01.06.2025;UTC;00:00;00:15;reBAP;Qualitätsgesichert;EUR/MWh;90,68;90,68\n", encoding="utf-8")
    I.parse()
    a = pl.read_parquet(I.OUT / "id_aep.parquet")
    assert a["id_aep"].to_list() == [61.18, -1063.14]
    assert str(a["ts_utc"][1]) == "2025-06-01 00:15:00+00:00"
    b = pl.read_parquet(I.OUT / "rebap.parquet")
    assert b["rebap_short"].to_list() == [90.68] and b["rebap_long"].to_list() == [90.68]
