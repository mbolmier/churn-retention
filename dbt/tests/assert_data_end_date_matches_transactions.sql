-- The observation period in dbt_project.yml must match the loaded data.
select max(cast(invoice_date as date)) as last_day
from {{ source('raw', 'online_retail') }}
having max(cast(invoice_date as date)) != date '{{ var("data_end_date") }}'
