# Live Demo Script (5 to 7 minutes)

**Before the teacher arrives** (2 minutes of preparation)

1. Open a terminal in the project folder and activate the environment: `venv\Scripts\Activate.ps1`.
2. Start the app: `streamlit run app.py`. The browser opens on the Overview page.
3. Check the sidebar: both models say **READY** and Track A data says **KAGGLE_REAL**.
4. Optional: in *Settings*, press **Delete all transactions** (and confirm) so the demo starts from zero.

The small line at the top of the sidebar says **Academic prototype, NOT REAL BANK TRANSACTIONS** (and the Live Simulation page repeats it above the feed) - point to it first.

---

## Order of the demo

| Time | Page | What you do | What you say |
|---|---|---|---|
| 0:00 | **Overview** | Show the empty dashboard. | "This is an academic prototype. It has two parts: manual testing and a live simulation. Nothing here is a real bank - all data is synthetic or from a public research dataset." |
| 0:30 | **Manual Testing** | Click preset **Normal purchase**, press *Assess transaction*. | "The form is checked first. The trained model gives a risk score. This one is SAFE, about 0 out of 100. The credit-limit check is shown separately." |
| 1:15 | Manual Testing | Click **Limit exceeded**, assess. | "The amount is above the available credit, so the limit rule says LIMIT EXCEEDED - but the AI still says SAFE. Going over a limit is not fraud by itself, so we keep the two checks separate." |
| 2:00 | Manual Testing | Click **OTP verified but suspicious**, assess. | "Here the OTP was verified but the transaction is HIGH RISK (about 68). It combines a new device, a foreign place, late night and a large amount. The blue note explains that OTP lowers risk but does not guarantee safety - for example after a SIM swap. The reasons below come from the model: each factor is replaced by a normal value and the transaction is re-scored." |
| 3:00 | Manual Testing | Type a negative amount, press *Assess*. | "Bad input is blocked with a clear message and nothing is saved." (Then fix it.) |
| 3:30 | **Live Simulation** | Press **START**. Watch 10 seconds. Switch speed to **5 / second**. | "Now the app creates fake transactions by itself. Every single one goes through the same trained model. The feed, alerts and the chart update every second." |
| 4:30 | Live Simulation | Press **PAUSE**, wait 3 seconds, then **RESUME**. | "Pause really stops the counters, and resume carries on without a burst. The generator uses a time accumulator: it adds elapsed time times the speed and creates a whole transaction for each whole unit." |
| 5:15 | Live Simulation | Scroll to *Synthetic evaluation*. | "The simulator secretly knows which fake transactions were 'fraud'. That hidden label is stored in a separate table and the model never sees it. This panel compares the model with it - it is synthetic, not real fraud." |
| 5:45 | **Fraud Alerts** | Show the alert feed and the two charts. | "Every alert has reasons from the model. The charts show which device and OTP statuses the alerts had." |
| 6:15 | **Model Performance** | Open *Track A*, point to the comparison table and the selected model. Press **Score held-out Kaggle sample**. | "These are real saved results from training on the Kaggle data. The model was chosen on validation PR-AUC, and the test set was only used for the final report. The button scores 200 held-out rows the model never trained on." |
| 6:45 | (Optional) **Settings** | Move the threshold slider. | "A lower threshold raises more alerts. It affects manual testing and the simulation straight away." |

If you are short of time, skip the negative-amount step and the Settings page.

---

## If something goes wrong

| Problem | What to do |
|---|---|
| The browser page does not load | Check the terminal for an error. Run `streamlit run app.py --server.port 8502` and open `http://localhost:8502`. |
| A red box says model files are missing | Run `python -m src.train_model --track B` (about 6 seconds), reload the page. Track A needs `--track A` (about 15 minutes) - the zip already contains trained models, so this normally does not happen. |
| The live feed does not update | Check that the badge says **RUNNING**. Press the browser's refresh button, then START again. If it still does not move, say that the same logic is tested with a fake clock (`tests/test_page_live.py`) and show the passing tests. |
| Everything looks stuck or the page errors | Stop the app (Ctrl+C), start it again. The data is saved in `data/transactions.db`, so nothing is lost. |
| The teacher asks for a fresh start | *Settings -> Delete all transactions -> Yes*. |
| You need proof without the app | Run `python -m pytest tests/test_required_scenarios.py -v`. It runs the 19 required scenarios with the real models and takes under a minute. |
| The Track A tab shows an "DEMO DATA WARNING" | That means `creditcard.csv` was missing when Track A was trained, so the demo data was used. Say so honestly; the pipeline is the same. |

**Golden rule:** never claim a number you cannot read off the screen. All results come from the saved files in `reports/`.
