import json
import os
import tempfile
from datetime import datetime
from typing import Optional
import gradio as gr
import pandas as pd
import joblib
from fpdf import FPDF
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
import uvicorn

model = joblib.load("nigeria_house_model.pkl")
with open("locations.json", "r") as f:
    loc_data = json.load(f)

state_to_towns = loc_data["state_to_towns"]
states = sorted(state_to_towns.keys())
titles = loc_data["titles"]
town_medians = loc_data["town_medians"]

VALID_API_KEYS = set(os.getenv("BANK_API_KEYS", "demo-bank-key-2026").split(","))

def run_valuation_engine(state: str, town: str, prop_type: str, bedrooms: int,
                         bathrooms: int, parking: int, multiplier_2026: float = 4.0,
                         yield_pct: float = 4.5):
    toilets = bathrooms + 1
    state_town_key = f"{state} - {town}"
    input_data = pd.DataFrame({
        "bedrooms": [bedrooms],
        "bathrooms": [bathrooms],
        "toilets": [toilets],
        "parking_space": [parking],
        "total_rooms": [bedrooms + bathrooms + toilets],
        "bath_bed_ratio": [bathrooms / bedrooms],
        "state": [state],
        "state_town": [state_town_key],
        "title": [prop_type]
    })

    hist_price = float(model.predict(input_data)[0])
    price_2026 = hist_price * multiplier_2026
    low_est = price_2026 * 0.90
    high_est = price_2026 * 1.10
    annual_rent = price_2026 * (yield_pct / 100.0)
    area_hist_median = float(town_medians.get(state_town_key, hist_price))
    area_median_2026 = area_hist_median * multiplier_2026

    return {
        "state": state,
        "town": town,
        "property_type": prop_type,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "parking_space": parking,
        "currency": "NGN",
        "estimated_2026_purchase_mid": round(price_2026, 2),
        "estimated_2026_purchase_low": round(low_est, 2),
        "estimated_2026_purchase_high": round(high_est, 2),
        "estimated_annual_rent": round(annual_rent, 2),
        "neighborhood_2026_median": round(area_median_2026, 2),
        "historical_baseline_1x": round(hist_price, 2),
        "calibration_multiplier": multiplier_2026,
        "assumed_rental_yield_pct": yield_pct,
        "timestamp": datetime.utcnow().isoformat() + "Z"
    }

api = FastAPI(
    title="Nigeria Real Estate AI Valuation API",
    description="Automated Property Valuation Model (AVM) API for Nigerian mortgage banks, fintechs, and portals.",
    version="1.0.0"
)

class ValuationRequest(BaseModel):
    state: str = Field(..., example="Abuja")
    town: str = Field(..., example="Mabushi")
    property_type: str = Field(..., example="Detached Duplex")
    bedrooms: int = Field(..., ge=1, le=10, example=4)
    bathrooms: int = Field(..., ge=1, le=12, example=4)
    parking_space: int = Field(default=2, ge=0, le=15, example=3)
    multiplier_2026: float = Field(default=4.0, ge=1.0, le=8.0)
    yield_pct: float = Field(default=4.5, ge=1.0, le=12.0)

@api.post("/api/v1/valuate")
def valuate_property(req: ValuationRequest, x_api_key: Optional[str] = Header(None)):
    if x_api_key not in VALID_API_KEYS:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")
    if req.state not in state_to_towns:
        raise HTTPException(status_code=400, detail=f"Unsupported state: {req.state}")
    return run_valuation_engine(
        req.state, req.town, req.property_type, req.bedrooms,
        req.bathrooms, req.parking_space, req.multiplier_2026, req.yield_pct
    )

@api.get("/api/v1/locations")
def list_supported_locations(x_api_key: Optional[str] = Header(None)):
    if x_api_key not in VALID_API_KEYS:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")
    return {"states": state_to_towns, "property_types": titles}

def build_pdf_report(res: dict):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    pdf.set_fill_color(15, 76, 58)
    pdf.rect(0, 0, 210, 34, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_xy(15, 10)
    pdf.cell(0, 8, "NIGERIA REAL ESTATE AI VALUATION REPORT", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_x(15)
    pdf.cell(0, 6, f"Generated on {datetime.now().strftime('%d %B %Y')}  |  Automated Market Intelligence", ln=True)

    pdf.set_text_color(30, 30, 30)
    pdf.set_y(44)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "1. Subject Property Specifications", ln=True)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(4)

    specs = [
        ("State / Location:", f"{res['town']}, {res['state']}"),
        ("Property Classification:", res['property_type']),
        ("Configuration:", f"{res['bedrooms']} Bedrooms  |  {res['bathrooms']} Bathrooms  |  {res['bathrooms'] + 1} Toilets"),
        ("Parking Capacity:", f"{res['parking_space']} Vehicles"),
        ("Market Calibration:", f"{res['calibration_multiplier']}x (2026 Market Adjustment)  |  {res['assumed_rental_yield_pct']}% Yield")
    ]
    for label, val in specs:
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(60, 7, label)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 7, val, ln=True)

    pdf.ln(6)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "2. Estimated 2026 Market Valuation", ln=True)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(5)

    pdf.set_fill_color(242, 247, 245)
    pdf.rect(15, pdf.get_y(), 180, 38, "F")
    start_y = pdf.get_y() + 4

    pdf.set_xy(20, start_y)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(75, 8, "Estimated 2026 Purchase Range:")
    pdf.set_text_color(15, 76, 58)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, f"NGN {res['estimated_2026_purchase_low']:,.0f}  -  NGN {res['estimated_2026_purchase_high']:,.0f}", ln=True)

    pdf.set_text_color(30, 30, 30)
    pdf.set_x(20)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(75, 8, "Estimated Annual Rental Value:")
    pdf.cell(0, 8, f"NGN {res['estimated_annual_rent']:,.0f} / year", ln=True)

    pdf.set_x(20)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(75, 8, "Neighborhood 2026 Median Benchmark:")
    pdf.cell(0, 8, f"NGN {res['neighborhood_2026_median']:,.0f} (All property types in {res['town']})", ln=True)

    pdf.set_y(start_y + 42)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "3. Valuation Methodology & Advisory Notes", ln=True)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(3)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.multi_cell(
        0, 5.5,
        "This automated valuation was generated using a Gradient Boosting machine learning model "
        "trained on over 13,000 Nigerian residential listings across 14 states. Final transaction values "
        "may vary depending on title documentation (C of O, Governor's Consent, R of O), estate "
        "infrastructure, land size (sqm), and interior finishing quality.\n\n"
        "Enterprise API Integration & Advisory Desk: +234 800 000 0000."
    )

    safe_town = res['town'].replace(" ", "_")
    tmp_path = os.path.join(tempfile.gettempdir(), f"{safe_town}_Valuation_Report.pdf")
    pdf.output(tmp_path)
    return tmp_path

def update_towns(selected_state):
    town_list = state_to_towns.get(selected_state, [])
    return gr.Dropdown(choices=town_list, value=town_list[0] if town_list else None)

def web_ui_handler(state, town, prop_type, bedrooms, bathrooms, parking, multiplier_2026, yield_pct):
    res = run_valuation_engine(state, town, prop_type, bedrooms, bathrooms, parking, multiplier_2026, yield_pct)
    pdf_file = build_pdf_report(res)
    return (
        f"₦{res['estimated_2026_purchase_low']:,.0f} – ₦{res['estimated_2026_purchase_high']:,.0f}",
        f"₦{res['estimated_annual_rent']:,.0f} / year",
        f"₦{res['historical_baseline_1x']:,.0f}",
        pdf_file
    )

with gr.Blocks(title="🇳🇬 Nigeria Real Estate AI Estimator & API") as demo:
    gr.Markdown("# 🇳🇬 Nigeria Real Estate AI Price & Rent Estimator")
    gr.Markdown("Generate instant 2026 valuations, download a **free PDF report**, or integrate via our **REST API (`/docs`)**.")

    with gr.Row():
        state_dd = gr.Dropdown(choices=states, value="Abuja" if "Abuja" in states else states[0], label="State")
        town_dd = gr.Dropdown(choices=state_to_towns.get("Abuja", []), value="Mabushi", label="City / Neighborhood")
        type_dd = gr.Dropdown(choices=titles, value="Detached Duplex", label="Property Type")

    with gr.Row():
        bed_sl = gr.Slider(1, 8, value=4, step=1, label="Bedrooms")
        bath_sl = gr.Slider(1, 8, value=4, step=1, label="Bathrooms")
        park_sl = gr.Slider(1, 10, value=3, step=1, label="Parking Spaces")

    with gr.Row():
        mult_sl = gr.Slider(1.0, 6.0, value=4.0, step=0.5, label="2026 Market Multiplier (4.0x = Standard Finished)")
        yield_sl = gr.Slider(2.0, 8.0, value=4.5, step=0.5, label="Annual Rental Yield (%)")

    btn = gr.Button("Calculate & Generate PDF Report", variant="primary")

    with gr.Row():
        out_2026 = gr.Textbox(label="💰 Estimated 2026 Purchase Range (±10%)")
        out_rent = gr.Textbox(label="🔑 Estimated Annual Rent")
        out_hist = gr.Textbox(label="📉 Historical Dataset Baseline")

    pdf_download = gr.File(label="📄 Download Official PDF Valuation Report")

    gr.Markdown(
        "---\n"
        "### 🏦 Bank & Fintech API Access | 🔎 Verified Property Advisory\n"
        "- **Interactive API Documentation:** Append `/docs` to this app's URL to test `POST /api/v1/valuate`.\n"
        "- **Enterprise API Keys & Verified Listings:** **[Chat on WhatsApp](https://wa.me)**"
    )

    state_dd.change(fn=update_towns, inputs=state_dd, outputs=town_dd)
    btn.click(
        fn=web_ui_handler,
        inputs=[state_dd, town_dd, type_dd, bed_sl, bath_sl, park_sl, mult_sl, yield_sl],
        outputs=[out_2026, out_rent, out_hist, pdf_download]
    )

app = gr.mount_gradio_app(api, demo, path="/")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)
