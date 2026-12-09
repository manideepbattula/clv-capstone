# Reference data: CDNOW sample

`cdnow_summary.csv` is the standard CDNOW sample (2,357 customers) used in Fader, Hardie & Lee (2005),
"Counting Your Customers the Easy Way: An Alternative to the Pareto/NBD Model", Marketing Science, and in
Fader & Hardie (2013), "The Gamma-Gamma Model of Monetary Value". This copy comes from the `lifetimes` Python package
(MIT licence), file `lifetimes/datasets/cdnow_customers_summary_with_transactions.csv`.

Columns: `x` repeat purchases, `t_x` week of the last purchase, `T` weeks observed, `zbar` average repeat-purchase
value. Week 10 uses it only to prove that its BG/NBD and Gamma-Gamma code reproduces the published results.
