import shutil

import pytest

from src.datos_aduanas import DIR_DATASET, cargar_dataset_aduanas, particion_holdout
from src.model import entrenar


@pytest.fixture(scope="session")
def df():
    return cargar_dataset_aduanas()


@pytest.fixture(scope="session")
def pipe(df):
    """Modelo base de la app: entrenado sin el holdout fijo."""
    return entrenar(particion_holdout(df)[0])


@pytest.fixture
def copia_dataset(tmp_path):
    """Copia del dataset para romperlo a propósito sin tocar data/."""
    destino = tmp_path / "customs"
    shutil.copytree(DIR_DATASET / "documents", destino / "documents")
    shutil.copy(DIR_DATASET / "metadata.csv", destino / "metadata.csv")
    return destino
