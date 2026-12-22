// Consulta Power Query (M) de referência para importar CSVs gerados por:
//   python -m src.export_powerbi
// Parâmetro esperado: CsvFolderPath (ex.: "C:\Projects\ML\ames_housing\data\powerbi").

let
    CsvRaw = Csv.Document(
        File.Contents(CsvFolderPath & "\fato_vendas.csv"),
        [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
    ),
    Headers = Table.PromoteHeaders(CsvRaw, [PromoteAllScalars = true])
in
    Headers
