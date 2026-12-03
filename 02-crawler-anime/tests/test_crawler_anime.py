import csv
from pathlib import Path

import crawler


def test_extrae_ficha_desde_html_local():
    html = """
    <div class="anime__details__text"><h3>Serie de ejemplo</h3>
    <p class="sinopsis">Una aventura de prueba.</p></div>
    <ul><li>Géneros: <a>Aventura</a><a>Fantasía</a></li></ul>
    """
    url = "https://jkanime.net/serie-de-ejemplo/"
    assert crawler.extraer_datos_anime(html, url) == {
        "URL": url, "Titulo": "Serie de ejemplo", "Generos": "Aventura, Fantasía",
        "Resena": "Una aventura de prueba.",
    }
    assert crawler.extraer_datos_anime("<title>Directorio</title>", url) is None


def test_descubre_fichas_y_directorios_y_descarta_enlaces_ajenos():
    html = """
    <a href="/serie/1/">episodio</a><a href="/serie/2/">otro episodio</a>
    <a href="/genero/aventura/">género</a><a href="/login/">entrar</a>
    <a href="https://example.org/ficha/">externo</a>
    """
    fichas, directorios = crawler.extraer_nuevas_urls(html, crawler.URL_SEMILLA)
    assert fichas == {"https://jkanime.net/serie/"}
    assert directorios == {"https://jkanime.net/genero/aventura/"}


def test_motor_escribe_csv_sin_acceder_a_internet(monkeypatch, tmp_path):
    archivo = tmp_path / "captura.csv"
    url_ficha = "https://jkanime.net/serie-de-ejemplo/"
    ficha = {"URL": url_ficha, "Titulo": "Serie, de ejemplo", "Generos": "Fantasía", "Resena": "Prueba."}

    def procesar_html_local(url):
        if url == crawler.URL_SEMILLA:
            return url, None, {url_ficha}, set()
        return url, ficha if url == url_ficha else None, set(), set()

    monkeypatch.setattr(crawler, "procesar_url", procesar_html_local)
    monkeypatch.setattr(crawler, "ARCHIVO_CSV", archivo)
    monkeypatch.setattr(crawler, "LIMITE_ANIMES", 1)
    crawler.iniciar_crawler()
    with archivo.open(encoding="utf-8-sig", newline="") as flujo:
        assert list(csv.DictReader(flujo)) == [ficha]


def test_csv_original_tiene_el_esquema_del_crawler():
    ruta = Path(crawler.__file__).with_name("animes_jkanime.csv")
    with ruta.open(encoding="utf-8-sig", newline="") as flujo:
        lector = csv.DictReader(flujo)
        assert lector.fieldnames == ["URL", "Titulo", "Generos", "Resena"]
        assert next(lector)["Titulo"]
