-- Manual cancellation lines: stock code M on a C invoice. They are not products, so
-- stg_transactions drops them (D-012), yet some cancel a whole order that stg_transactions
-- keeps. Subtracted from the value of a customer in the gain curve (D-021), and counted by
-- the cancellation features like any other cancellation (D-027). Same exact-copy rule as
-- stg_transactions.
with source as (
    select * from {{ source('raw', 'online_retail') }}
),

deduplicated as (
    select
        *,
        row_number() over (
            partition by
                invoice, stock_code, description, quantity, invoice_date, price, customer_id, country
            order by source_sheet, source_row
        ) as copy_number
    from source
)

select
    invoice,
    quantity * price as line_amount,
    invoice_date,
    cast(invoice_date as date) as invoice_day,
    customer_id
from deduplicated
where copy_number = 1
    and customer_id is not null
    and invoice like 'C%'
    and stock_code = 'M'
    and quantity < 0
    and price > 0
