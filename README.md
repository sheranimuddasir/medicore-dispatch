# MediCore: Ambulance Dispatch & ER Triage

A dispatch console for a city's emergency service. It follows each emergency from the
phone call to the patient leaving hospital.

## Run it

Windows: double-click `run_app.bat`. The first start installs the packages (1-3 minutes),
then the browser opens. Keep the black window open while you use the app.

Any system: `pip install -r requirements.txt` then `streamlit run app.py`
(opens at http://localhost:8501).

## Sign in

One admin account runs everything. On the first start the app asks you to choose its username and
password (at least 8 characters). This only works on the computer that runs it, at http://localhost:8501.

The account is kept in `data/users.json` with a salted password hash, never the plain password. If
the password is lost, stop the app, delete that file and start again to choose a new one. Nothing
else is lost. Refreshing the page signs you out.

## Put it online

1. Create the account on your own computer first, then run `python auth.py`. It prints four lines with the
   username, the password hash and the time zone. Keep them private.
2. Push the project to GitHub. `.gitignore` keeps `data/` and `venv/` out of it.
3. On share.streamlit.io create an app from the repository with the file `app.py`. Under
   **Advanced settings** paste the four lines into **Secrets**.

The online app then has the same username and password as this computer. Without the four lines it shows
"Not set up yet" and nobody can sign in. Emergencies are kept in a file, so the online app can lose them
when the server restarts.

## The console

Everything is on one screen with four tabs.

- **Operations:** the call form, the live map and every emergency in progress, in four columns from
  the call to the hospital.
- **Hospitals and beds:** patients, beds and doctors of all hospitals, with discharge.
- **Records:** all emergencies, the timeline of each one, the ambulance fleet and the activity log.
- **Planning tools:** surge planner, mass-casualty planner, new station sites, response-time estimator,
  model comparison.

## How an emergency is handled

| Status | What the admin does | Next status |
|---|---|---|
| New call | Enters what the caller says, which rates the call, and presses **Send to dispatch** | Awaiting dispatch |
| Awaiting dispatch | Reviews the planned ambulance and presses **Dispatch ambulance** | En route to scene |
| En route to scene | Presses **Enter vitals**, types the paramedics' measurements, checks the new rating and sends the patient to a hospital | Transporting |
| Transporting | Presses **Arrived at hospital** | In ER, or Waiting for bed |
| In ER, Waiting for bed, Admitted | Confirms each ER step, takes the vitals again when asked, and presses **Discharge** | Discharged |

- High urgency always comes first in a queue. Among the others, a long wait moves a patient up.
- **Needs attention** lists waits over the limit, vitals that are too old and patients getting worse.
- If no ambulance is free, the call stays in the queue.
- If no hospital has a suitable bed, the patient goes to the nearest one that can treat
  them and waits. If another hospital becomes ready first, **Transfer** moves them there. The bed is
  assigned as soon as one becomes free.
- No patient moves by themselves: staff confirm every ER step. An admitted patient goes to a ward bed as
  soon as one is free, and the ER bed and doctor become available.
- **Speed up 15 min** skips ahead, to see how waiting limits work.
- An emergency can be cancelled until the patient arrives at the hospital. Cancelling releases the
  ambulance, bed and doctor.
- The console can be open in several windows. They update on their own within about 5 seconds, and
  a step that was already done in another window is refused with a message.

The state is saved to `data/state.json`, so refreshing or restarting loses nothing. Delete that
file while the app is stopped to start from a fresh shift.

## Colours

Red, orange and green always mean High, Medium and Low urgency and always come with the word.
Yellow marks a reserved bed. A free bed is green and an occupied one is grey.

## Urgency rules

The if-then rules in `rules.py` decide the rating. Models trained on generated past cases give a second
opinion beside it and never change it. The app shows the reasons and the steps of the reasoning.

- **Call:** High if unconscious, not breathing normally, heavy bleeding, or chest pain at 40 or older.
  Medium for chest pain under 40 or minor bleeding.
- **Vitals:** alertness, oxygen, breathing rate, blood pressure, heart rate, temperature, pain and bleeding.
  The limits for heart rate, breathing rate and blood pressure depend on age.
- **Other warning signs:** stroke, seizure, severe allergic reaction, poisoning and major injury are High.
  Pregnancy is Medium, or High with bleeding.
- **Staff concern:** a written reason raises the rating by one level. Nobody can lower a rating by hand.

All limits and probabilities were set by hand for this project. They are not clinically validated.

## Course topics used

| Topic | Course week / lab | Where it is used |
|---|---|---|
| Forward and backward chaining, propositional logic | Weeks 2, 7 / Lab 2 | Urgency rules and "How this was decided" (`rules.py`) |
| Uninformed and informed search, A* | Weeks 2-4 / Labs 3, 4 | Ambulance routes with traffic (`search.py`, `city.py`) |
| Constraint satisfaction | Week 5 / Lab 6 | Beds and doctors, mass-casualty planner (`csp.py`, `ops.py`) |
| Minimax and alpha-beta | Week 6 / Lab 5 | Surge planner (`adversarial.py`) |
| Markov chains | Week 9 | Next ER step and time left (`markov.py`) |
| Hidden Markov model, Viterbi | Week 10 | Is a patient getting worse? (`hmm.py`) |
| KNN, Naive Bayes, decision tree, SVM, neural network | Weeks 11-13 / Labs 8, 9, 13 | Second opinion and model comparison (`ml.py`) |
| Regression | Week 12 / Lab 10 | Response-time estimate (`ml.py`) |
| Clustering | Week 13 | New station sites (`ml.py`) |
| Fuzzy logic | Week 14 | Queue priority from urgency and waiting time (`fuzzy.py`) |

Not used: Q-learning, CNN and Bayesian neural network.

## Files

- `app.py`: entry point
- `views.py`: the sign-in page and the console
- `ui_common.py`: styling, map and shared widgets
- `ops.py`: pipeline and saved state
- `auth.py`: admin account and password check
- `rules.py`: urgency rules and the reasoning with them
- `triage.py`, `triage_intake.py`: rating with second opinion, reading the caller's text
- `fuzzy.py`: queue priority
- `hmm.py`: trend of a patient's condition
- `ml.py`: models
- `search.py`: routing
- `csp.py`: bed and doctor assignment
- `adversarial.py`: surge planning
- `markov.py`: patient flow
- `city.py`: map
- `data_gen.py`: past-call data
- `run_checks.py`: prints performance figures in the console
- `test_pipeline.py`: tests the pipeline, the triage reasoning and the sign-in, using a temporary folder
