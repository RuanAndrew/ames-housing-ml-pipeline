// Consulta Power Query (M) de referência para conectar diretamente às views PostgreSQL.
// Requer o provedor Npgsql instalado no Windows (veja docs/POWERBI.md).
// Parâmetros esperados: PgServer (ex.: "localhost:5432") e PgDatabase (ex.: "ames_housing").

let
    Banco = PostgreSQL.Database(PgServer, PgDatabase),
    FatoVendas = Banco{[Schema = "public", Item = "vw_pbi_fato_vendas"]}[Data]
in
    FatoVendas
