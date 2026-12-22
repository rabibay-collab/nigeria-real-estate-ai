import csv
import io
import json
import os
import sqlite3
import tempfile
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional
import gradio as gr
import pandas as pd
import joblib
import requests
from fpdf import FPDF
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from apscheduler.schedulers.background import BackgroundScheduler
from google import genai
from google.genai import types
import uvicorn

# ==========================================
# 1. LOAD MODEL & DYNAMIC MARKET STATE
# ==========================================
model = joblib.load("nigeria_house_model.pkl")
with open("locations.json", "r") as f:
    loc_data = json.load(f)

state_to_towns = loc_data["state_to_towns"]
states = sorted(state_to_towns.keys())
titles = loc_data["titles"]
town_medians = loc_data["town_medians"]

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

def parse_api_keys() -> dict:
    raw = os.getenv("BANK_API_KEYS", "Default_Client:demo-bank-key-2026")
    key_map = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            client_name, secret = item.split(":", 1)
            key_map[secret.strip()] = client_name.strip()
        else:
            key_map[item] = f"Client_{item[:6]}"
    return key_map

CLIENT_KEY_MAP = parse_api_keys()

# ==========================================
# 2. SQLITE API USAGE METERING FOR BILLING
# ==========================================
DB_PATH = "api_usage.db"

def init_usage_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS api_usage_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                client_name TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                billing_month TEXT NOT NULL,
                state TEXT,
                town TEXT,
                created_at TEXT NOT NULL
            )
        """)

def log_api_call(client_name: str, endpoint: str, state: str = "", town: str = ""):
    now = datetime.utcnow()
    billing_month = now.strftime("%Y-%m")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO api_usage_logs (client_name, endpoint, billing_month, state, town, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (client_name, endpoint, billing_month, state, town, now.isoformat() + "Z")
        )

def authenticate_client(x_api_key: Optional[str]) -> str:
    if not x_api_key or x_api_key not in CLIENT_KEY_MAP:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")
    return CLIENT_KEY_MAP[x_api_key]

init_usage_db()

# ==========================================
# 3. AUTONOMOUS MARKET-CALIBRATION AGENT
# ==========================================
MARKET_STATE_FILE = "live_market_state.json"

def load_market_state():
    if os.path.exists(MARKET_STATE_FILE):
        with open(MARKET_STATE_FILE, "r") as f:
            return json.load(f)
    return {
        "live_multiplier_2026": 4.0,
        "last_autonomous_sync": "Initial Baseline (4.0x)",
        "agent_notes": "Houser calibrated 2026 baseline active (4.0x)."
    }

def save_market_state(state_dict):
    with open(MARKET_STATE_FILE, "w") as f:
        json.dump(state_dict, f, indent=2)

def autonomous_market_sync_agent():
    current = load_market_state()
    try:
        resp = requests.get("https://er-api.com", timeout=10)
        if resp.status_code == 200:
            ngn_rate = resp.json().get("rates", {}).get("NGN", 1550.0)
            macro_ratio = round(max(3.5, min(6.0, (ngn_rate / 415.0) * 1.05)), 2)
            current["live_multiplier_2026"] = macro_ratio
            current["last_autonomous_sync"] = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
            current["agent_notes"] = f"Auto-calibrated from live NGN macro feed (₦{ngn_rate:,.0f}/USD -> {macro_ratio}x multiplier)."
            save_market_state(current)
    except Exception:
        pass

scheduler = BackgroundScheduler()
scheduler.add_job(autonomous_market_sync_agent, "interval", hours=24)

@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    scheduler.start()
    autonomous_market_sync_agent()
    yield
    scheduler.shutdown(wait=False)

# ==========================================
# 4. CORE VALUATION TOOL
# ==========================================
def run_valuation_engine(state: str, town: str, prop_type: str = "Detached Duplex",
                         bedrooms: int = 4, bathrooms: int = 4, parking: int = 3,
                         multiplier_2026: Optional[float] = None, yield_pct: float = 4.5) -> dict:
    if multiplier_2026 is None:
        multiplier_2026 = load_market_state()["live_multiplier_2026"]

    available_towns = state_to_towns.get(state, [])
    if town not in available_towns and available_towns:
        matches = [t for t in available_towns if town.lower() in t.lower()]
        town = matches[0] if matches else available_towns[0]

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
        "platform": "Houser",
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
        "calibration_multiplier": multiplier_2026,
        "assumed_rental_yield_pct": yield_pct
    }

# ==========================================
# 5. HOUSER AGENTIC AI ADVISOR
# ==========================================
def run_real_estate_agent(user_goal: str) -> str:
    if not GEMINI_API_KEY:
        return "⚠️ GEMINI_API_KEY is missing in Render Environment Variables."

    client = genai.Client(api_key=GEMINI_API_KEY)

    def valuate_nigeria_property_tool(state: str, town: str, property_type: str, bedrooms: int) -> str:
        """Tool that queries Houser's trained Nigerian ML valuation model for a specific state, town, property type, and bedroom count."""
        res = run_valuation_engine(state=state, town=town, prop_type=property_type, bedrooms=bedrooms)
        return json.dumps(res)

    system_instruction = (
        "You are Houser AI, an autonomous Nigerian Real Estate Investment & Mortgage Underwriting Agent. "
        "When a user or bank asks a question comparing areas, budgets, or rental yields, "
        "ALWAYS call `valuate_nigeria_property_tool` for every relevant location mentioned "
        "before writing a clear, data-backed Naira recommendation."
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=user_goal,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=[valuate_nigeria_property_tool],
            temperature=0.2
        )
    )
    return response.text

# ==========================================
# 6. HOUSER FASTAPI BANK & CSV BILLING ENDPOINTS
# ==========================================
api = FastAPI(
    title="Houser — Nigerian Real Estate AI & Bank Valuation API",
    description="Automated Property Valuation Model (AVM), Agentic Underwriting Advisor, and Monthly Billing Metering API.",
    version="2.2.0",
    lifespan=lifespan
)

class ValuationRequest(BaseModel):
    state: str = Field(..., example="Abuja")
    town: str = Field(..., example="Mabushi")
    property_type: str = Field(..., example="Detached Duplex")
    bedrooms: int = Field(..., ge=1, le=10, example=4)
    bathrooms: int = Field(..., ge=1, le=12, example=4)
    parking_space: int = Field(default=3, ge=0, le=15)
    multiplier_2026: Optional[float] = Field(default=None)
    yield_pct: float = Field(default=4.5)

class AgentQueryRequest(BaseModel):
    prompt: str = Field(..., example="Compare a 4-bed Detached Duplex in Mabushi vs Life Camp Abuja for a ₦350M budget.")

@api.post("/api/v1/valuate")
def valuate_property(req: ValuationRequest, x_api_key: Optional[str] = Header(None)):
    client_name = authenticate_client(x_api_key)
    result = run_valuation_engine(
        req.state, req.town, req.property_type, req.bedrooms,
        req.bathrooms, req.parking_space, req.multiplier_2026, req.yield_pct
    )
    log_api_call(client_name, "/api/v1/valuate", req.state, req.town)
    result["billed_client"] = client_name
    return result

@api.post("/api/v1/agent/advise")
def bank_agent_endpoint(req: AgentQueryRequest, x_api_key: Optional[str] = Header(None)):
    client_name = authenticate_client(x_api_key)
    analysis = run_real_estate_agent(req.prompt)
    log_api_call(client_name, "/api/v1/agent/advise")
    return {"platform": "Houser", "billed_client": client_name, "agent_analysis": analysis, "market_state": load_market_state()}

@api.get("/api/v1/admin/usage")
def get_monthly_billing_usage(billing_month: Optional[str] = None, x_api_key: Optional[str] = Header(None)):
    """Returns JSON summary of per-client monthly API calls for billing."""
    caller = authenticate_client(x_api_key)
    target_month = billing_month or datetime.utcnow().strftime("%Y-%m")

    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT client_name, endpoint, COUNT(*) as call_count
            FROM api_usage_logs
            WHERE billing_month = ?
            GROUP BY client_name, endpoint
            ORDER BY call_count DESC
            """,
            (target_month,)
        ).fetchall()

    summary = {}
    for client_name, endpoint, count in rows:
        summary.setdefault(client_name, {"total_calls": 0, "breakdown": {}})
        summary[client_name]["total_calls"] += count
        summary[client_name]["breakdown"][endpoint] = count

    return {
        "platform": "Houser",
        "billing_month": target_month,
        "requested_by": caller,
        "clients": summary
    }

@api.get("/api/v1/admin/usage/csv")
def export_monthly_billing_csv(
    billing_month: Optional[str] = None,
    price_per_call_ngn: float = 250.0,
    x_api_key: Optional[str] = Header(None)
):
    """One-click downloadable CSV invoice spreadsheet for Excel/accounting."""
    authenticate_client(x_api_key)
    target_month = billing_month or datetime.utcnow().strftime("%Y-%m")

    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT client_name, endpoint, COUNT(*) as call_count
            FROM api_usage_logs
            WHERE billing_month = ?
            GROUP BY client_name, endpoint
            ORDER BY client_name ASC, call_count DESC
            """,
            (target_month,)
        ).fetchall()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Platform", "Billing Month", "Client Name", "API Endpoint",
        "Total Calls", "Unit Rate (NGN)", "Total Amount Due (NGN)"
    ])

    for client_name, endpoint, count in rows:
        amount_due = round(count * price_per_call_ngn, 2)
        writer.writerow([
            "Houser", target_month, client_name, endpoint,
            count, f"{price_per_call_ngn:.2f}", f"{amount_due:.2f}"
        ])

    output.seek(0)
    filename = f"Houser_Invoice_{target_month}.csv"
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )

@api.get("/api/v1/market-status")
def market_status():
    return load_market_state()

# ==========================================
# 7. HOUSER GRADIO WEB INTERFACE
# ==========================================
def build_pdf_report(res: dict):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_fill_color(15, 76, 58)
    pdf.rect(0, 0, 210, 34, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_xy(15, 10)
    pdf.cell(0, 8, "HOUSER - NIGERIA PROPERTY VALUATION REPORT", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_x(15)
    pdf.cell(0, 6, f"Generated on {datetime.now().strftime('%d %B %Y')}  |  Houser Automated Market Intelligence", ln=True)

    pdf.set_text_color(30, 30, 30)
    pdf.set_y(44)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, f"Property: {res['bedrooms']}-Bed {res['property_type']} in {res['town']}, {res['state']}", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, f"Estimated 2026 Purchase Range: NGN {res['estimated_2026_purchase_low']:,.0f} - NGN {res['estimated_2026_purchase_high']:,.0f}", ln=True)
    pdf.cell(0, 8, f"Estimated Annual Rent: NGN {res['estimated_annual_rent']:,.0f} / year ({res['assumed_rental_yield_pct']}% yield)", ln=True)
    pdf.cell(0, 8, f"Neighborhood 2026 Median: NGN {res['neighborhood_2026_median']:,.0f}", ln=True)

    tmp_path = os.path.join(tempfile.gettempdir(), f"Houser_{res['town'].replace(' ', '_')}_Valuation.pdf")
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
        pdf_file
    )

live_state = load_market_state()

with gr.Blocks(title="🏠 Houser | Nigeria Real Estate AI") as demo:
    gr.Markdown("# 🏠 Houser — Nigeria Real Estate AI Estimator & Advisor")
    gr.Markdown(f"**🤖 Houser Market Agent Status:** `{live_state['agent_notes']}` *(Last synced: {live_state['last_autonomous_sync']})*")

    with gr.Tab("📊 Valuation Calculator & PDF"):
        with gr.Row():
            state_dd = gr.Dropdown(choices=states, value="Abuja" if "Abuja" in states else states[0], label="State")
            town_dd = gr.Dropdown(choices=state_to_towns.get("Abuja", []), value="Mabushi", label="City / Neighborhood")
            type_dd = gr.Dropdown(choices=titles, value="Detached Duplex", label="Property Type")
        with gr.Row():
            bed_sl = gr.Slider(1, 8, value=4, step=1, label="Bedrooms")
            bath_sl = gr.Slider(1, 8, value=4, step=1, label="Bathrooms")
            park_sl = gr.Slider(1, 10, value=3, step=1, label="Parking Spaces")
        with gr.Row():
            mult_sl = gr.Slider(1.0, 6.0, value=live_state["live_multiplier_2026"], step=0.1, label="Auto-Calibrated 2026 Multiplier")
            yield_sl = gr.Slider(2.0, 8.0, value=4.5, step=0.5, label="Annual Rental Yield (%)")

        btn = gr.Button("Calculate & Generate Houser PDF Report", variant="primary")
        with gr.Row():
            out_2026 = gr.Textbox(label="💰 Estimated 2026 Purchase Range (±10%)")
            out_rent = gr.Textbox(label="🔑 Estimated Annual Rent")
            pdf_download = gr.File(label="📄 Download Official Houser PDF Valuation Report")     
            whatsapp_num = os.getenv("WHATSAPP_NUMBER", "2348000000000").replace("+", "").replace(" ", "")
            gr.Markdown(
             f"---\n"
             f"### 🔎 Need Verified Properties, Physical Inspection, or Bank API Keys?\n"
             f"Connect directly with **Houser Advisory** for vetted listings and C-of-O verification: "
             f"**[💬 Chat With Houser on WhatsApp](https://wa.me/{whatsapp_num}?text=Hello%20Houser%2C%20I%20just%20checked%20a%20property%20valuation%20and%20would%20like%20assistance.)**"
             )


        state_dd.change(fn=update_towns, inputs=state_dd, outputs=town_dd)
        btn.click(
            fn=web_ui_handler,
            inputs=[state_dd, town_dd, type_dd, bed_sl, bath_sl, park_sl, mult_sl, yield_sl],
            outputs=[out_2026, out_rent, pdf_download]
        )

    with gr.Tab("🤖 Houser Autonomous Property Advisor"):
        gr.Markdown("Ask complex investment or underwriting questions. **Houser AI** will automatically query multiple neighborhoods and synthesize a data-backed recommendation.")
        agent_input = gr.Textbox(
            lines=3,
            placeholder="e.g., Compare a 4-bedroom Detached Duplex in Mabushi vs Wuye vs Life Camp Abuja, and tell me which gives better rental income for a ₦350M budget.",
            label="Ask Houser AI"
        )
        agent_btn = gr.Button("Run Houser AI Analysis", variant="primary")
        agent_output = gr.Markdown(label="Houser Investment & Valuation Memo")
        agent_btn.click(fn=run_real_estate_agent, inputs=agent_input, outputs=agent_output)

app = gr.mount_gradio_app(api, demo, path="/")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)
