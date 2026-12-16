"""Build the capstone presentation / report PDF from project outputs."""
import json
from pathlib import Path
from reportlab.lib.pagesizes import landscape
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
GH = "https://github.com/karim-mammadov/ibm-ds-capstone"
W, H = 960, 540
res = json.load(open(ROOT / "outputs/model_results.json"))
sql = json.load(open(ROOT / "outputs/sql_results.json"))
CH = ROOT / "outputs/charts"

c = canvas.Canvas(str(ROOT / "Data_Science_Capstone_Project_Report.pdf"), pagesize=(W, H))
c.setTitle("Data Science Capstone Project Report")
n = [0]


def page(title, bullets=(), image=None, url=None, caption=None, small=False):
    n[0] += 1
    c.setFillColorRGB(0.05, 0.2, 0.45)
    c.rect(0, H - 70, W, 70, fill=1, stroke=0)
    c.setFillColorRGB(1, 1, 1)
    c.setFont("Helvetica-Bold", 28)
    c.drawString(30, H - 47, title)
    c.setFillColorRGB(0, 0, 0)
    y = H - 105
    width_chars = 52 if image else 95
    for b in bullets:
        words, line, lines = b.split(), "", []
        for w in words:
            if len(line) + len(w) + 1 > width_chars:
                lines.append(line)
                line = w
            else:
                line = (line + " " + w).strip()
        lines.append(line)
        c.setFont("Helvetica", 15 if not small else 12)
        for i, l in enumerate(lines):
            c.drawString(40 if i == 0 else 56, y, ("- " if i == 0 else "") + l)
            y -= 22 if not small else 17
        y -= 6
    if image:
        img = ImageReader(str(CH / image))
        iw, ih = img.getSize()
        s = min(470 / iw, 400 / ih)
        c.drawImage(img, 460, H - 90 - ih * s, iw * s, ih * s)
        if caption:
            c.setFont("Helvetica-Oblique", 10)
            c.drawString(460, H - 100 - ih * s, caption)
    if url:
        c.setFont("Helvetica", 12)
        c.setFillColorRGB(0, 0, 0.8)
        c.drawString(30, 30, "GitHub: " + url)
    c.setFillColorRGB(0.4, 0.4, 0.4)
    c.setFont("Helvetica", 10)
    c.drawRightString(W - 20, 20, str(n[0]))
    c.showPage()


best = res["best_model"]
m = res["models"]
page("Data Science Capstone Project Report", [
    "SpaceX Falcon 9 First Stage Landing Prediction",
    "IBM Applied Data Science Capstone - Karim Mammadov",
    "Project repository: " + GH])
page("Executive Summary", [
    "Methods: SpaceX REST API + Wikipedia web scraping, data wrangling, SQL EDA, visual EDA, Folium map, Plotly Dash dashboard, and ML classification.",
    "Four classifiers tuned with GridSearchCV (cv=10): Logistic Regression, SVM, Decision Tree, KNN.",
    f"Key result: best model {best} (CV accuracy {m[best]['cv_accuracy']:.2%}, test accuracy {m[best]['test_accuracy']:.2%}); 3 of 4 models reach 83.33% on the 18-sample test set.",
    "Landing success rose over time: later flights, newer boosters and reuse correlate with success; overall 66.7% of 90 launches landed.",
], url=GH)
page("Introduction", [
    "Background: SpaceX advertises Falcon 9 launches at about $62M versus $165M+ for competitors, because the first stage can be reused.",
    "Problem: predict whether the Falcon 9 first stage will land successfully, so the cost of a launch can be estimated, e.g. for a competing bidder.",
    "Questions: which features (payload, orbit, site, flight number, reuse) drive landing success, and which classifier predicts it best?",
], url=GH)
page("Data Collection - SpaceX API", [
    "Flowchart: request https://api.spacexdata.com/v4/launches/past -> normalise JSON -> call rockets / launchpads / payloads / cores endpoints by ID -> build dataframe -> keep Falcon 9 only -> fill missing PayloadMass with the mean -> save CSV.",
    "Key phrases: requests.get(), .json_normalize(), helper functions getBoosterVersion, getLaunchSite, getPayloadData, getCoreData.",
    "Result: 90 Falcon 9 launches with 17 features plus Class label.",
], url=GH + "/blob/main/src/01_data_collection_api.py")
page("Data Collection - Web Scraping", [
    "Flowchart: HTTP GET Wikipedia 'List of Falcon 9 and Falcon Heavy launches' -> BeautifulSoup parse -> locate launch tables -> extract flight no., date, time, booster, site, payload, orbit, customer, outcome -> dataframe -> CSV.",
    "Key phrases: requests, BeautifulSoup, find_all('table'), row parsing helpers.",
], url=GH + "/blob/main/src/02_data_collection_webscraping.py")
page("Data Wrangling Methodology", [
    "Counted launches per site and orbit, and counted landing outcome categories.",
    "Labelled outcomes: True Ocean / True RTLS / True ASDS = 1 (success); False * / None = 0 (failure).",
    "Created the Class column; overall success rate = 66.7%.",
    "Missing PayloadMass filled with the mean; LandingPad nulls kept as category. One-hot encoding of Orbit, LaunchSite, LandingPad, Serial for modelling.",
], url=GH + "/blob/main/src/03_data_wrangling.py")
page("EDA with Data Visualization", [
    "Scatter plots: Flight Number vs Launch Site, Payload vs Launch Site, Flight Number vs Orbit, Payload vs Orbit - to see how experience and mass affect success.",
    "Bar chart: success rate by orbit - which orbits are most reliable.",
    "Line chart: yearly success trend - improvement over time.",
    "Feature engineering: dummy variables for categorical features.",
], url=GH + "/blob/main/src/05_eda_visualization.py")
page("EDA with SQL", [
    "10 SQL queries against SPACEXTABLE (SQLite): unique launch sites; 5 'CCA%' records; total payload for NASA (CRS) = 45,596 kg; average payload for F9 v1.1 = 2,534.67 kg; first ground-pad success 2015-12-22; drone-ship successes with 4000-6000 kg payload; mission outcome counts; boosters with max payload; 2015 drone-ship failures; ranking of landing outcomes 2010-06-04..2017-03-20.",
], url=GH + "/blob/main/src/04_eda_sql.py")
page("Interactive Visual Analytics (Folium and Plotly Dash)", [
    "Folium map: circle and marker for each launch site, green/red markers for success/failure of each launch (marker clusters), MousePosition and distance lines to coastline, railway, highway and city.",
    "Plotly Dash app: site dropdown, payload RangeSlider, success pie chart (all sites or one site) and payload vs. class scatter coloured by booster version.",
    "Folium: " + GH + "/blob/main/src/06_folium_map.py",
    "Dash: " + GH + "/blob/main/spacex_dash_app.py",
], url=GH, small=True)
page("EDA Results - Flight Number vs Launch Site", [
    "Scatter plot of flight number vs launch site, coloured by class.",
    "Success rate increases with flight number at every site; early flights mostly failed.",
], "01_flight_vs_launch_site.png", GH)
page("EDA Results - Payload vs Launch Site", [
    "Scatter of payload mass vs launch site.",
    "VAFB-SLC has no heavy payload (>10,000 kg) launches; heavy payloads succeed more at CCAFS and KSC.",
], "02_payload_vs_launch_site.png", GH)
page("EDA Results - Success Rate by Orbit (bar chart)", [
    "Orbits ES-L1, GEO, HEO, SSO have the highest success rates; SO has none; GTO is the lowest of the large orbits.",
], "03_success_rate_by_orbit.png", GH)
page("EDA Results - Flight Number vs Orbit", [
    "In LEO success relates to the number of flights; for GTO no clear relationship.",
], "04_flight_vs_orbit.png", GH)
page("EDA Results - Payload vs Orbit", [
    "With heavy payloads, successful landings are more frequent for PO, LEO and ISS; GTO is mixed.",
], "05_payload_vs_orbit.png", GH)
page("EDA Results - Yearly Success Trend", [
    "Success rate grew from 2013 to 2020, with a clear rise after 2015 as landing technique and reuse matured.",
], "06_yearly_success_trend.png", GH)

# SQL result slides
page("EDA with SQL - Launch Sites, Payloads and First Success", [
    "Unique launch sites: " + ", ".join(r["Launch_Site"] for r in sql["q1_unique_launch_sites"]["rows"]),
    "Q2: 5 records with launch sites starting 'CCA' (e.g. 2010-06-04 F9 v1.0 B0003, CCAFS LC-40).",
    "Q3: total payload mass of NASA (CRS) = %s kg" % sql["q3_nasa_crs_total_payload"]["rows"][0]["Total_Payload_Mass_KG"],
    "Q4: average payload mass of F9 v1.1 = %s kg" % sql["q4_f9_v11_avg_payload"]["rows"][0]["Avg_Payload_Mass_KG"],
    "Q5: first successful ground-pad landing = %s" % sql["q5_first_ground_pad_success"]["rows"][0]["First_Ground_Pad_Success_Date"],
], url=GH + "/blob/main/outputs/sql_results.json")
page("EDA with SQL - Success Rates, Rankings and Time Analysis", [
    "Q6 drone-ship successes with payload 4000-6000 kg: " + ", ".join(r["Booster_Version"] for r in sql["q6_drone_ship_4000_6000"]["rows"]),
    "Q7 mission outcomes: " + "; ".join("%s=%s" % (r["Mission_Outcome"].strip(), r["Total_Count"]) for r in sql["q7_mission_outcome_counts"]["rows"]),
    "Q8 boosters with max payload (15,600 kg): " + ", ".join(r["Booster_Version"] for r in sql["q8_max_payload_boosters"]["rows"][:3]) + " ...",
    "Q9 2015 drone-ship failures: " + "; ".join("%s (%s)" % (r["Booster_Version"], r["Month"]) for r in sql["q9_2015_drone_ship_failures"]["rows"]),
    "Q10 ranking 2010-06-04..2017-03-20: " + "; ".join("%s=%s" % (r["Landing_Outcome"], r["Outcome_Count"]) for r in sql["q10_rank_landing_outcomes"]["rows"][:4]) + " ...",
], url=GH + "/blob/main/outputs/sql_results.json", small=True)
page("Folium Map - Launch Sites and Launch Records", [
    "Each of the 4 launch sites marked with a circle and label; all sites are close to the coast and in the US south/west.",
    "Marker clusters: green = successful, red = failed launch. KSC LC-39A has the highest success ratio.",
], "07_folium_site_and_proximity.png", GH + "/blob/main/outputs/spacex_launch_sites.html")
page("Folium Map - Proximity Analysis", [
    "Distance lines from the launch site to coastline, railway, highway and city.",
    "Sites are near coast (safety over water), near railways and highways (logistics), and far from cities (safety).",
], "07_folium_site_and_proximity.png", GH + "/blob/main/src/06_folium_map.py")
page("Plotly Dash - Success Pie Charts", [
    "All sites: KSC LC-39A contributes the largest share of successful launches.",
    "Single site pie: success vs failure ratio per site, selected with the dropdown.",
], "08_dash_pie_charts.png", GH + "/blob/main/spacex_dash_app.py")
page("Plotly Dash - Payload vs Launch Outcome", [
    "Scatter of payload vs class with RangeSlider, coloured by booster version category.",
    "Low-to-mid payloads (about 2,000-5,500 kg) have the highest success; booster version FT dominates successes.",
], "09_dash_payload_scatter.png", GH + "/blob/main/spacex_dash_app.py")
page("Predictive Analysis - Model Comparison", [
    "Data standardised; 80/20 split (72 train / 18 test); GridSearchCV with cv=10.",
] + ["%s: CV %.2f%%, test %.2f%%, F1 %.3f" % (k, v["cv_accuracy"] * 100, v["test_accuracy"] * 100, v["f1_score"]) for k, v in m.items()],
    "10_model_accuracy_comparison.png", GH + "/blob/main/src/08_predictive_modeling.py")
page("Predictive Analysis - Confusion Matrix", [
    f"Best model: {best} (highest CV accuracy {m[best]['cv_accuracy']:.2%}); params {m[best]['best_params']}.",
    "Confusion matrix [[3,3],[0,12]]: all 12 landings are predicted correctly; 3 of 6 failures are false positives.",
    "Precision 0.80, recall 1.00, F1 0.889.",
], "11_best_model_confusion_matrix.png", GH + "/blob/main/outputs/model_results.json")
page("Conclusion and Insights", [
    "Landing success improves with flight number, booster reuse, Block version and year; orbit and payload matter.",
    "KSC LC-39A is the most successful site; SSO, HEO, GEO, ES-L1 orbits are most reliable.",
    f"{best}, Logistic Regression and KNN each reach 83.3% test accuracy; the small test set (18) limits confidence - the Decision Tree is weakest (72.2%).",
    "Innovative insight: a probability-based model could price launches by landing risk; next steps: more data, ensemble models, and re-running as new launches arrive.",
], url=GH)
c.save()
print("pages:", n[0])
