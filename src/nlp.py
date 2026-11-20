"""Preprocesamiento de texto en español para AutoKnowledge."""
import re
import unicodedata

# Palabras vacías frecuentes en español (lista propia, sin descargas externas).
STOPWORDS = set("""
a al algo algun alguna algunas alguno algunos ante antes aqui asi aun aunque bajo cada como con contra cual cuales
cuando de del desde donde durante e el ella ellas ellos en entre era eran es esa esas ese eso esos esta estan estas
este esto estos fue fueron ha han hasta hay la las le les lo los mas me mi mientras muy ni no nos nuestra nuestro o
otra otras otro otros para pero poco por porque que quien quienes se sea sean segun ser si sido sin sobre su sus
tambien tanto te tiene tienen todo todos tras tu un una unas uno unos usa usan y ya
debe deben necesita necesitan requiere solicita solicitan sera seran puede pueden
""".split())


def quitar_acentos(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def limpiar(texto: str) -> str:
    """Minúsculas, sin acentos ni signos, sin stopwords ni tokens de 1-2 letras."""
    texto = quitar_acentos(str(texto).lower())
    texto = re.sub(r"[^a-z0-9\s]", " ", texto)
    tokens = [t for t in texto.split() if t not in STOPWORDS and len(t) > 2]
    return " ".join(tokens)


LONG_RAIZ = 6  # derivación ligera: empleado/empleados/empleada -> "emplea" (mejora el solapamiento léxico)


def raiz(palabra: str) -> str:
    return palabra[:LONG_RAIZ]


def normalizar(texto: str) -> str:
    """limpiar() + derivación ligera. Es el preprocesador que usa el vectorizador TF-IDF."""
    return " ".join(raiz(t) for t in limpiar(texto).split())


def palabras_por_raiz(texto: str) -> dict[str, str]:
    """raíz -> palabra original (para mostrar términos legibles en la interfaz)."""
    return {raiz(t): t for t in limpiar(texto).split()}
