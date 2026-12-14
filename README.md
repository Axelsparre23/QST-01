# QST-01

Private research project for quantitative swing-trading backtests.

## Automatic run
GitHub Actions runs the backtest on weekdays after European market close (18:00 Europe/Stockholm, with CET/CEST handling). Reports are uploaded as a downloadable workflow artifact under **Actions → QST-01 daily research run**.

The project archive is stored as `QST-01-project.zip`. The workflow extracts it and runs the deterministic backtest. No OpenAI API key is required.

## Important
This is a research prototype, not a broker-connected trading system. Backtest results are not live performance. Review the project README and its data, execution, survivorship-bias, and risk limitations before interpreting any output.
