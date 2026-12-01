# Datos y seguridad

## Modelo de datos

```mermaid
erDiagram
    reportes ||--o{ correcciones : recibe
    modelos {
        bigint version PK
        timestamptz creado
        int num_reportes
        real f1_macro
        text ruta_archivo
        boolean activo
    }
    reportes {
        text id PK
        text texto
        text categoria
        real confianza
        text estado
        text origen
        timestamptz fecha
    }
    correcciones {
        bigint id PK
        text reporte_id FK
        text categoria_predicha
        text categoria_final
        real confianza
        timestamptz fecha
    }
```

## Esquema propuesto para PostgreSQL

```sql
create sequence reportes_num start 101;  -- REP-001 a REP-100 son el histórico

create function siguiente_id_reporte() returns text
language plpgsql as $$
declare n bigint := nextval('reportes_num');
begin
    -- al menos 3 dígitos, sin truncar a partir de 1000
    return 'REP-' || lpad(n::text, greatest(3, length(n::text)), '0');
end $$;

create table reportes (
    id        text primary key default siguiente_id_reporte(),
    texto     text not null,
    categoria text not null,
    confianza real,
    estado    text not null check (estado in ('validado', 'automatico', 'pendiente')),
    origen    text not null check (origen in ('historico', 'nuevo')),
    fecha     timestamptz not null default now()
);
create index reportes_estado_idx on reportes (estado);

create table correcciones (
    id                 bigint generated always as identity primary key,
    reporte_id         text not null references reportes (id),
    categoria_predicha text not null,
    categoria_final    text not null,
    confianza          real,
    fecha              timestamptz not null default now()
);
create index correcciones_reporte_idx on correcciones (reporte_id);

create table modelos (
    version         bigint generated always as identity primary key,
    creado          timestamptz not null default now(),
    num_reportes    integer not null,
    f1_macro        real not null,
    ruta_archivo    text,
    commit_codigo   text,
    version_sklearn text not null,
    activo          boolean not null default false
);
create unique index un_modelo_activo on modelos (activo) where activo;

alter table reportes     enable row level security;
alter table correcciones enable row level security;
alter table modelos      enable row level security;
```

Al ordenar por ID, usar `order by length(id), id`; el orden alfabético colocaría `REP-1000` antes de `REP-101`.

La carga inicial del CSV debe usar `insert ... on conflict (id) do nothing`, para que dos arranques simultáneos no fallen.

## Almacenamiento de modelos (opcional)

```text
modelos/                      bucket privado
└── autoknowledge/
    ├── v1.joblib
    └── v2.joblib
```

- Cada versión usa un nombre nuevo; no se sobrescribe.
- La fila de `modelos` indica cuál está activa. Para volver atrás se activa una versión anterior.
- El archivo depende del código (`src/nlp.py`) y de la versión de scikit-learn; ambos se registran. Si no coinciden, se reentrena desde la base.
- Cargar un archivo `joblib` puede ejecutar código: solo se cargan archivos propios desde el bucket privado. [`skops`](https://skops.readthedocs.io/) es una alternativa más restrictiva.

## Seguridad

| Riesgo | Control |
|---|---|
| Credenciales en el repositorio | Usar *secrets* y excluir `.streamlit/secrets.toml` en `.gitignore` |
| Tablas expuestas por la API de Supabase | Activar Row Level Security sin políticas públicas |
| La conexión de la app omite esas políticas | Mantener la cadena de conexión solo en el servidor; evaluar un rol propio con permisos mínimos y sus políticas |
| La clave secreta omite las políticas de Storage | Usarla solo en el servidor y rotarla si se filtra |
| Cualquiera con el enlace puede usar la app | Añadir autenticación (por ejemplo `st.login` con un proveedor OIDC) antes de usar datos reales |
| Reportes con datos personales de empleados | Usar datos ficticios en la demostración y definir quién accede y cuánto tiempo se conservan |
