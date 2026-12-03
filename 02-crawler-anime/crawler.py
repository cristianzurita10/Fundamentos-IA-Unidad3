from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import threading
from urllib.parse import urljoin, urlparse
from bs4 import BeautifulSoup
import cloudscraper

# Configuración inicial
URL_SEMILLA = "https://jkanime.net/"
ARCHIVO_CSV = "animes_jkanime.csv"
LIMITE_ANIMES = 550  # Meta entre 500 y 600 animes
HILOS_SIMULTANEOS = 8  # Descarga de 8 en 8 para ir mucho más rápido

csv_lock = threading.Lock()


def crear_scraper():
    return cloudscraper.create_scraper(
        browser={"browser": "chrome", "platform": "windows", "mobile": False}
    )


# PASO 1 y PASO 2: Petición HTTP y obtención de HTML
def obtener_html(url, scraper):
    try:
        respuesta = scraper.get(url, timeout=8)
        if respuesta.status_code == 200:
            return respuesta.text
        return None
    except Exception:
        return None


# PASO 3: Extracción de Título, Sinopsis y Géneros
def extraer_datos_anime(html, url):
    soup = BeautifulSoup(html, "html.parser")

    # 1. Extraer Géneros
    generos = []
    for li in soup.find_all("li"):
        texto_li = li.get_text()
        if any(p in texto_li for p in ["Genero:", "Géneros:", "Género:", "Generos:"]):
            enlaces = li.find_all("a")
            generos = [a.get_text(strip=True) for a in enlaces if a.get_text(strip=True)]
            if generos:
                break

    contenedor_info = (
        soup.find("div", class_="anime__details__text")
        or soup.find("div", class_="anime_info")
        or soup.find("div", class_="anime__details__content")
    )

    if not contenedor_info and not generos:
        return None

    # 2. Extraer Título
    titulo = None
    if contenedor_info:
        h_tag = contenedor_info.find(["h3", "h2", "h1"])
        if h_tag:
            titulo = h_tag.get_text(strip=True)

    if not titulo:
        meta_title = soup.find("meta", property="og:title")
        if meta_title and meta_title.get("content"):
            titulo = (
                meta_title["content"]
                .replace(" - JKAnime", "")
                .replace("Ver ", "")
                .strip()
            )

    if not titulo or titulo.lower() in ["jkanime", "sin título", "directorio"]:
        return None

    # 3. Extraer Reseña / Sinopsis
    resena = None
    sinopsis_tag = soup.find("p", class_="sinopsis") or soup.find("p", rel="sinopsis")
    if not sinopsis_tag and contenedor_info:
        sinopsis_tag = contenedor_info.find("p")

    if sinopsis_tag:
        resena = sinopsis_tag.get_text(strip=True)

    if not resena:
        meta_desc = soup.find("meta", property="og:description") or soup.find(
            "meta", attrs={"name": "description"}
        )
        if meta_desc and meta_desc.get("content"):
            resena = meta_desc["content"].strip()

    return {
        "URL": url,
        "Titulo": titulo,
        "Generos": ", ".join(generos) if generos else "Sin género",
        "Resena": resena if resena else "Sin reseña",
    }


def guardar_en_csv(datos, nombre_archivo):
    with csv_lock:
        with open(nombre_archivo, mode="a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f, fieldnames=["URL", "Titulo", "Generos", "Resena"]
            )
            writer.writerow(datos)
            f.flush()  # Fuerza el guardado inmediato en el disco


# PASO 4: Descubrimiento de nuevas URLs
def extraer_nuevas_urls(html, url_base):
    soup = BeautifulSoup(html, "html.parser")
    urls_animes = set()
    urls_directorios = set()

    rutas_excluidas = {
        "directorio", "horario", "top", "historial", "buscar",
        "login", "registro", "terminos-y-condiciones", "politica-de-privacidad",
        "genero", "letra", "usuario", "error", "assets", "cdn", "ova", "pelicula"
    }

    for a_tag in soup.find_all("a", href=True):
        href = a_tag["href"]
        url_completa = urljoin(url_base, href)
        parsed = urlparse(url_completa)

        if "jkanime.net" not in parsed.netloc or parsed.scheme not in ["http", "https"]:
            continue

        partes_ruta = [p for p in parsed.path.strip("/").split("/") if p]
        if not partes_ruta:
            continue

        primera_parte = partes_ruta[0]

        if primera_parte in ["genero", "directorio"]:
            urls_directorios.add(url_completa)
        elif primera_parte not in rutas_excluidas and "." not in primera_parte:
            url_ficha = f"https://jkanime.net/{primera_parte}/"
            urls_animes.add(url_ficha)

    return urls_animes, urls_directorios


def procesar_url(url):
    scraper = crear_scraper()
    html = obtener_html(url, scraper)
    if not html:
        return url, None, set(), set()

    es_directorio = (
        url == URL_SEMILLA or "/genero/" in url or "/directorio" in url
    )
    datos = None if es_directorio else extraer_datos_anime(html, url)
    nuevos_animes, nuevos_dirs = extraer_nuevas_urls(html, url)

    return url, datos, nuevos_animes, nuevos_dirs


# MOTOR PRINCIPAL DEL CRAWLER (RÁPIDO Y CON CONTADOR)
def iniciar_crawler():
    with open(ARCHIVO_CSV, mode="w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["URL", "Titulo", "Generos", "Resena"]
        )
        writer.writeheader()

    # Semillas iniciales para arrancar con decenas de animes desde el segundo 1
    cola_urls = deque([
        URL_SEMILLA,
        "https://jkanime.net/directorio/",
        "https://jkanime.net/genero/accion/",
        "https://jkanime.net/genero/comedia/",
        "https://jkanime.net/genero/romance/",
        "https://jkanime.net/genero/aventura/",
        "https://jkanime.net/genero/ファンタジー/",
        "https://jkanime.net/genero/drama/",
    ])
    urls_visitadas = set(cola_urls)

    animes_guardados = 0
    paginas_revisadas = 0

    print(f"=== INICIANDO CRAWLER TURBO (Meta: {LIMITE_ANIMES} animes) ===")

    with ThreadPoolExecutor(max_workers=HILOS_SIMULTANEOS) as executor:
        while cola_urls and animes_guardados < LIMITE_ANIMES:
            # Tomamos un lote de URLs para procesar al mismo tiempo
            lote = []
            while cola_urls and len(lote) < HILOS_SIMULTANEOS * 2:
                lote.append(cola_urls.popleft())

            futuros = {executor.submit(procesar_url, url): url for url in lote}

            for futuro in as_completed(futuros):
                if animes_guardados >= LIMITE_ANIMES:
                    break

                paginas_revisadas += 1
                url_actual, datos_anime, nuevos_animes, nuevos_dirs = futuro.result()

                if datos_anime:
                    guardar_en_csv(datos_anime, ARCHIVO_CSV)
                    animes_guardados += 1
                    print(
                        f"[✓] [ANIME #{animes_guardados}/{LIMITE_ANIMES}] "
                        f"(Pág #{paginas_revisadas}) -> {datos_anime['Titulo']} "
                        f"| Géneros: {datos_anime['Generos'][:35]}"
                    )
                else:
                    print(
                        f"[...] [Guardados: {animes_guardados}/{LIMITE_ANIMES}] "
                        f"(Explorando pág #{paginas_revisadas}: {url_actual}) "
                        f"| En cola: {len(cola_urls)}"
                    )

                # Agregar nuevos animes al frente de la cola para priorizar el CSV
                for u_anime in nuevos_animes:
                    if u_anime not in urls_visitadas:
                        urls_visitadas.add(u_anime)
                        cola_urls.appendleft(u_anime)

                # Agregar directorios al final de la cola por si faltan más enlaces
                for u_dir in nuevos_dirs:
                    if u_dir not in urls_visitadas:
                        urls_visitadas.add(u_dir)
                        cola_urls.append(u_dir)

    print(
        f"\n=========================================="
        f"\n[FINALIZADO] Se guardaron {animes_guardados} animes en '{ARCHIVO_CSV}'."
        f"\nTotal de páginas revisadas: {paginas_revisadas}"
        f"\n=========================================="
    )


if __name__ == "__main__":
    iniciar_crawler()