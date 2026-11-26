-- customer_value recomputes gross sales over the same 90-day window as customer_features:
-- both must agree, so the net value differs from sales_90d only by the cancellations.
select v.customer_id, v.cutoff_date, v.gross_sales_90d, f.sales_90d
from {{ ref('customer_value') }} as v
inner join {{ ref('customer_features') }} as f using (customer_id, cutoff_date)
where abs(v.gross_sales_90d - f.sales_90d) > 1e-6
