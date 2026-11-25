-- Cleaned transaction lines. Rules and their audit figures: docs/decisions.md (D-012).
with source as (
    select * from {{ source('raw', 'online_retail') }}
),

deduplicated as (
    -- Exact copies: the period present in both Excel sheets, and repeated rows in one sheet.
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
    invoice like 'C%' as is_cancellation,
    stock_code,
    description,
    quantity,
    price,
    quantity * price as line_amount,
    invoice_date,
    cast(invoice_date as date) as invoice_day,
    customer_id,
    country,
    source_sheet,
    source_row
from deduplicated
where copy_number = 1
    and customer_id is not null                       -- churn is defined per customer
    and invoice not like 'A%'                         -- bad-debt adjustments
    and regexp_matches(stock_code, '{{ var("product_code_regex") }}')  -- products only
    and price > 0
    and (
        (invoice like 'C%' and quantity < 0)          -- cancellation lines
        or (invoice not like 'C%' and quantity > 0)   -- sale lines
    )
