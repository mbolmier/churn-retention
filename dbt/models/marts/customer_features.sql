-- Features per (customer, cutoff), computed ONLY from transactions strictly before the
-- cutoff. Windows stop at 180 days: the first cutoffs have about six months of history.
-- Cancellations count at their own date, without being tied back to the original invoice.
with population as (
    select * from {{ ref('int_customer_cutoffs') }}
),

history as (
    select
        pop.customer_id,
        pop.cutoff_date,
        t.invoice,
        t.is_cancellation,
        t.stock_code,
        t.line_amount,
        t.invoice_date,
        t.invoice_day,
        t.country,
        date_diff('day', t.invoice_day, pop.cutoff_date) as days_before
    from population as pop
    inner join {{ ref('stg_transactions') }} as t
        on t.customer_id = pop.customer_id
        and t.invoice_day < pop.cutoff_date  -- the only line that lets data in
),

aggregated as (
    select
        customer_id,
        cutoff_date,
        max(invoice_day) filter (where not is_cancellation) as last_purchase_day,
        min(days_before) filter (where not is_cancellation) as recency_days,
        max(days_before) filter (where not is_cancellation) as tenure_days,
        count(distinct invoice_day) filter (where not is_cancellation) as n_purchase_days,
        count(distinct invoice_day) filter (where not is_cancellation and days_before <= 30)
            as n_purchase_days_30d,
        count(distinct invoice_day) filter (where not is_cancellation and days_before <= 90)
            as n_purchase_days_90d,
        count(distinct invoice_day) filter (where not is_cancellation and days_before <= 180)
            as n_purchase_days_180d,
        count(distinct invoice) filter (where not is_cancellation and days_before <= 90)
            as n_invoices_90d,
        count(distinct invoice) filter (where not is_cancellation and days_before <= 180)
            as n_invoices_180d,
        coalesce(sum(line_amount) filter (where not is_cancellation and days_before <= 90), 0)
            as sales_90d,
        coalesce(sum(line_amount) filter (where not is_cancellation and days_before <= 180), 0)
            as sales_180d,
        count(distinct stock_code) filter (where not is_cancellation and days_before <= 180)
            as n_distinct_products_180d,
        count(distinct invoice) filter (where is_cancellation and days_before <= 180)
            as n_cancelled_invoices_180d,
        coalesce(-sum(line_amount) filter (where is_cancellation and days_before <= 180), 0)
            as cancelled_amount_180d,
        arg_max(country, invoice_date) as last_country
    from history
    group by customer_id, cutoff_date
)

select
    a.customer_id,
    a.cutoff_date,
    pop.split,
    a.last_purchase_day,
    a.recency_days,
    a.tenure_days,
    a.n_purchase_days,
    a.n_purchase_days = 1 as is_one_time_buyer,
    a.n_purchase_days_30d,
    a.n_purchase_days_90d,
    a.n_purchase_days_180d,
    a.n_invoices_90d,
    a.n_invoices_180d,
    a.sales_90d,
    a.sales_180d,
    a.sales_180d / nullif(a.n_invoices_180d, 0) as avg_invoice_value_180d,
    a.n_distinct_products_180d,
    a.n_cancelled_invoices_180d,
    a.cancelled_amount_180d,
    a.cancelled_amount_180d / nullif(a.sales_180d, 0) as cancellation_rate_180d,
    -- Average gap between purchase days, and how late the customer is compared with it.
    case when a.n_purchase_days >= 2
        then (a.tenure_days - a.recency_days) / (a.n_purchase_days - 1.0)
    end as avg_days_between_purchases,
    case when a.n_purchase_days >= 2
        then a.recency_days / ((a.tenure_days - a.recency_days) / (a.n_purchase_days - 1.0))
    end as overdue_ratio,
    a.last_country,
    a.last_country = 'United Kingdom' as is_uk,
    month(a.cutoff_date) as cutoff_month
from aggregated as a
inner join population as pop using (customer_id, cutoff_date)
