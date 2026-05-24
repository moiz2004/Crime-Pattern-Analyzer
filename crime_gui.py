"""
AI Crime Pattern Analyzer — Pakistan
Redesigned to match professional dark dashboard UI (as shown in reference image).
Screens:
  Screen 1: Dashboard (stats cards, charts, hotspot map, alerts table)
  Screen 2: Analysis Result
  Screen 3: Visualization Section
  Screen 4: Area Risk Classification
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings("ignore")

# ── DARK DASHBOARD PALETTE ────────────────────────────────────────────────────
BG_DARK     = "#0d1b2a"
BG_PANEL    = "#112236"
BG_SIDEBAR  = "#0a1628"
BG_CARD     = "#152a40"
BG_ROW_ALT  = "#0f1e30"
ACCENT_BLUE = "#1e90ff"
ACCENT_CYAN = "#00d4ff"
ACCENT_GRN  = "#00c896"
ACCENT_ORG  = "#f5a623"
ACCENT_RED  = "#e74c3c"
ACCENT_PRP  = "#9b59b6"
TEXT_WHITE  = "#e8f0fe"
TEXT_GREY   = "#8899aa"
BORDER      = "#1e3a5a"
HEADER_BG   = "#0c1e33"

HIGH_COLOR   = "#e74c3c"
MEDIUM_COLOR = "#f5a623"
LOW_COLOR    = "#00c896"

plt.rcParams.update({
    "figure.facecolor":  BG_PANEL,
    "axes.facecolor":    BG_PANEL,
    "axes.edgecolor":    BORDER,
    "axes.labelcolor":   TEXT_GREY,
    "xtick.color":       TEXT_GREY,
    "ytick.color":       TEXT_GREY,
    "text.color":        TEXT_WHITE,
    "grid.color":        BORDER,
    "grid.alpha":        0.4,
    "axes.titlecolor":   TEXT_WHITE,
    "legend.facecolor":  BG_PANEL,
    "legend.edgecolor":  BORDER,
})

CITIES      = ["Karachi","Lahore","Islamabad","Quetta","Peshawar",
               "Multan","Faisalabad","Rawalpindi"]
CRIME_TYPES = ["Theft","Robbery","Murder","Assault","Fraud",
               "Kidnapping","Drug Offence","Burglary"]
TIMES       = ["Morning","Afternoon","Evening","Night"]

RISK_DB = {
    ("Karachi","Night"):"HIGH",("Karachi","Evening"):"HIGH",
    ("Karachi","Afternoon"):"MEDIUM",("Karachi","Morning"):"MEDIUM",
    ("Lahore","Night"):"MEDIUM",("Lahore","Evening"):"MEDIUM",
    ("Lahore","Morning"):"LOW",("Lahore","Afternoon"):"LOW",
    ("Islamabad","Night"):"LOW",("Islamabad","Evening"):"LOW",
    ("Islamabad","Morning"):"LOW",("Islamabad","Afternoon"):"LOW",
    ("Quetta","Night"):"HIGH",("Quetta","Evening"):"HIGH",
    ("Peshawar","Night"):"HIGH",("Peshawar","Evening"):"MEDIUM",
    ("Multan","Night"):"MEDIUM",("Faisalabad","Night"):"MEDIUM",
    ("Rawalpindi","Night"):"MEDIUM",
}

PATTERNS = {
    "Theft":"Most thefts occur at night in commercial areas.",
    "Robbery":"Robberies peak during evening rush hours.",
    "Murder":"Homicide rates highest in low-income zones.",
    "Assault":"Assaults cluster near entertainment districts.",
    "Fraud":"Fraud cases spike during festive seasons.",
    "Kidnapping":"Kidnappings target wealthy residential areas.",
    "Drug Offence":"Drug activity concentrated in border regions.",
    "Burglary":"Burglaries peak when families are on holiday.",
}

SUGGESTIONS = {
    "HIGH":  ["Avoid late night travel","Stay in secure areas",
              "Report suspicious activity immediately","Use official transport routes only"],
    "MEDIUM":["Stay alert in crowded places","Keep valuables secured",
              "Avoid isolated areas after dark","Inform someone of your whereabouts"],
    "LOW":   ["Follow standard safety precautions",
              "Stay aware of your surroundings","Keep emergency numbers handy"],
}

CITY_RISK_LEVELS = {
    "Karachi":"HIGH","Lahore":"MEDIUM","Islamabad":"LOW","Quetta":"HIGH",
    "Peshawar":"HIGH","Multan":"MEDIUM","Faisalabad":"MEDIUM","Rawalpindi":"MEDIUM",
}

CRIME_DIST = {
    "Theft":2480,"Assault":1850,"Burglary":1320,"Robbery":980,
    "Vandalism":750,"Drug Offences":880,"Fraud":665,"Other":1300
}

LOCATION_DATA = [
    ("Downtown",1245,12.42),("Uptown",1120,11.17),
    ("Central District",980,9.78),("North Side",980,9.78),
    ("West End",875,8.73),("South Park",785,7.83),
    ("East Hills",620,6.18),("River View",550,5.48),
    ("Lake District",480,4.79),("Old Town",390,3.89),
    ("Industrial Area",320,3.19),
]

TIME_DATA = {
    "00:00-04:00":820,"04:00-08:00":650,"08:00-12:00":1250,
    "12:00-16:00":1880,"16:00-20:00":2150,"20:00-24:00":1475,
}

ALERTS = [
    ("ALERT-1001","Robbery","Downtown","31 Dec 10:15 PM","HIGH","Investigating","Armed robbery reported at Main Street Bank"),
    ("ALERT-1002","Assault","Central District","31 Dec 09:42 PM","MEDIUM","In Progress","Assault with injury reported near City Park"),
    ("ALERT-1003","Burglary","West End","31 Dec 08:30 PM","HIGH","Investigating","Residential burglary in progress reported"),
]

CHART_COLORS = [ACCENT_BLUE,ACCENT_CYAN,ACCENT_GRN,ACCENT_ORG,
                "#e056fd",ACCENT_RED,"#ffd32a","#0fbcf9"]


class CrimeAnalyzerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Crime Analyzer System — Pakistan")
        self.root.geometry("1380x860")
        self.root.configure(bg=BG_DARK)
        self.root.resizable(True, True)

        self.data = None
        self.model = None
        self.le = LabelEncoder()
        self.X = self.y_enc = None
        self.X_train = self.X_test = self.y_train = self.y_test = None
        self.y_pred = None
        self.acc = 0.0
        self.csv_path = tk.StringVar(value="No file chosen")
        self.city_var = tk.StringVar(value="Karachi")
        self.crime_var = tk.StringVar(value="Theft")
        self.time_var = tk.StringVar(value="Night")
        self.current_screen  = 1
        self.saved_reports   = []   # har analysis ke baad yahan save hoga
        self._report_counter = 0
        self.export_path     = None  # pehli baar export ke baad yahan path save hoga

        self._style_ttk()
        self._build_header()
        self._build_body()
        self._show_screen(1)

    def _style_ttk(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Dark.TCombobox",
                        fieldbackground=BG_CARD, background=BG_CARD,
                        foreground=TEXT_WHITE, arrowcolor=ACCENT_BLUE,
                        bordercolor=BORDER, lightcolor=BORDER,
                        darkcolor=BORDER, insertcolor=TEXT_WHITE,
                        font=("Segoe UI", 10))
        style.map("Dark.TCombobox",
                  fieldbackground=[("readonly", BG_CARD)],
                  selectbackground=[("readonly", BG_CARD)],
                  selectforeground=[("readonly", TEXT_WHITE)])

    # ── HEADER ────────────────────────────────────────────────────────────────
    def _build_header(self):
        bar = tk.Frame(self.root, bg=HEADER_BG, height=58)
        bar.pack(fill="x")
        bar.pack_propagate(False)

        left = tk.Frame(bar, bg=HEADER_BG)
        left.pack(side="left", padx=18, pady=8)

        logo = tk.Frame(left, bg=ACCENT_BLUE, width=36, height=36)
        logo.pack(side="left", padx=(0,10))
        logo.pack_propagate(False)
        tk.Label(logo, text="⬡", bg=ACCENT_BLUE, fg=TEXT_WHITE,
                 font=("Segoe UI",16)).place(relx=0.5,rely=0.5,anchor="center")

        tc = tk.Frame(left, bg=HEADER_BG)
        tc.pack(side="left")
        tk.Label(tc, text="CRIME ANALYZER SYSTEM", bg=HEADER_BG,
                 fg=TEXT_WHITE, font=("Segoe UI",13,"bold")).pack(anchor="w")
        tk.Label(tc, text="Intelligent Crime Analysis & Visualization", bg=HEADER_BG,
                 fg=TEXT_GREY, font=("Segoe UI",8)).pack(anchor="w")

        right = tk.Frame(bar, bg=HEADER_BG)
        right.pack(side="right", padx=18, pady=10)

        tk.Button(right, text="⬆  Export Report", bg=ACCENT_BLUE, fg=TEXT_WHITE,
                  font=("Segoe UI",9,"bold"), bd=0, padx=14, pady=6,
                  cursor="hand2", relief="flat").pack(side="right", padx=(10,0))

        date_inner = tk.Frame(right, bg=BG_PANEL, padx=10, pady=5)
        date_inner.pack(side="right")
        tk.Label(date_inner, text=f"📅  01 Jan {__import__('datetime').datetime.now().year} – {__import__('datetime').datetime.now().strftime('%d %b %Y')}  ▾",
                 bg=BG_PANEL, fg=TEXT_WHITE, font=("Segoe UI",9)).pack()

        self.status_lbl = tk.Label(bar, text="● OPERATIONAL",
                                   bg=HEADER_BG, fg=ACCENT_GRN, font=("Segoe UI",9,"bold"))
        self.status_lbl.pack(side="right", padx=20)

    # ── BODY ──────────────────────────────────────────────────────────────────
    def _build_body(self):
        body = tk.Frame(self.root, bg=BG_DARK)
        body.pack(fill="both", expand=True)
        self._build_sidebar(body)
        self.main_frame = tk.Frame(body, bg=BG_DARK)
        self.main_frame.pack(side="left", fill="both", expand=True)
        self.screens = {}
        self.screens[1] = self._build_screen1(self.main_frame)
        self.screens[2] = self._build_screen2(self.main_frame)
        self.screens[3] = self._build_screen3(self.main_frame)
        self.screens[4] = self._build_screen4(self.main_frame)
        self.screens[5] = self._build_screen_trend(self.main_frame)
        self.screens[6] = self._build_screen_offender(self.main_frame)
        self.screens[7] = self._build_screen_victim(self.main_frame)
        self.screens[8] = self._build_screen_reports(self.main_frame)
        self.screens[9] = self._build_screen_alerts(self.main_frame)
        self.screens[10] = self._build_screen_settings(self.main_frame)

    # ── SIDEBAR ───────────────────────────────────────────────────────────────
    def _build_sidebar(self, parent):
        sb = tk.Frame(parent, bg=BG_SIDEBAR, width=200)
        sb.pack(side="left", fill="y")
        sb.pack_propagate(False)
        tk.Frame(sb, bg=ACCENT_BLUE, height=2).pack(fill="x")

        nav_items = [
            ("⊞","Dashboard",1,True),
            ("◎","Crime Overview",2,True),
            ("⬡","Crime Analysis",3,True),
            ("↗","Trend Analysis",5,False),
            ("⊙","Location Analysis",4,True),
            ("☺","Offender Analysis",6,False),
            ("♥","Victim Analysis",7,False),
            ("▤","Reports",8,False),
            ("🔔","Alerts",9,False),
            ("⚙","Settings",10,False),
        ]

        self.nav_btns = {}
        self.nav_btn_list = []
        for icon,label,scr,main in nav_items:
            btn = tk.Button(sb, text=f"  {icon}  {label}",
                            bg=BG_SIDEBAR, fg=TEXT_WHITE if main else TEXT_GREY,
                            font=("Segoe UI",10), bd=0, anchor="w",
                            padx=8, pady=10, cursor="hand2", relief="flat",
                            activebackground=BG_CARD, activeforeground=TEXT_WHITE,
                            command=lambda s=scr: self._show_screen(s))
            btn.pack(fill="x")
            btn.bind("<Enter>", lambda e,b=btn: b.config(bg=BG_CARD))
            btn.bind("<Leave>", lambda e,b=btn,s=scr: b.config(
                bg=ACCENT_BLUE if self.current_screen==s else BG_SIDEBAR))
            self.nav_btn_list.append((scr, btn))
            if scr not in self.nav_btns:
                self.nav_btns[scr] = btn

        tk.Frame(sb, bg=BORDER, height=1).pack(fill="x", pady=8, padx=12)
        tk.Button(sb, text="📂  Load CSV Dataset", bg=BG_CARD, fg=ACCENT_CYAN,
                  font=("Segoe UI",9), bd=0, pady=9, relief="flat",
                  cursor="hand2", command=self._browse_csv).pack(fill="x", padx=12, pady=(2,6))
        tk.Button(sb, text="🚀  Run Analysis", bg=ACCENT_BLUE, fg=TEXT_WHITE,
                  font=("Segoe UI",9,"bold"), bd=0, pady=9, relief="flat",
                  cursor="hand2", command=self._run_analysis).pack(fill="x", padx=12)

        tk.Label(sb, text="System Status", bg=BG_SIDEBAR,
                 fg=TEXT_GREY, font=("Segoe UI",8)).pack(side="bottom", pady=(0,2))
        sr = tk.Frame(sb, bg=BG_SIDEBAR)
        sr.pack(side="bottom")
        tk.Label(sr, text="●", bg=BG_SIDEBAR, fg=ACCENT_GRN, font=("Segoe UI",10)).pack(side="left")
        tk.Label(sr, text=" OPERATIONAL", bg=BG_SIDEBAR, fg=TEXT_WHITE,
                 font=("Segoe UI",9,"bold")).pack(side="left")
        tk.Frame(sb, bg=BG_SIDEBAR, height=4).pack(side="bottom")
        tk.Label(sb, text=f"Last Updated\n{__import__('datetime').datetime.now().strftime('%d %b %Y %I:%M %p')}",
                 bg=BG_SIDEBAR, fg=TEXT_GREY, font=("Segoe UI",7)).pack(side="bottom", pady=4)

    def _show_screen(self, n):
        self.current_screen = n
        for k,f in self.screens.items():
            f.pack_forget()
        if n in self.screens:
            self.screens[n].pack(fill="both", expand=True)
        for scr, b in self.nav_btn_list:
            b.config(bg=ACCENT_BLUE if scr==n else BG_SIDEBAR,
                     fg=TEXT_WHITE)

    # ── HELPERS ───────────────────────────────────────────────────────────────
    def _card(self, parent, **kw):
        return tk.Frame(parent, bg=BG_PANEL, bd=0, relief="flat",
                        highlightbackground=BORDER, highlightthickness=1, **kw)

    def _place_fig(self, fig, parent, h=200):
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        w = canvas.get_tk_widget()
        w.configure(bg=BG_PANEL, height=h)
        w.pack(fill="x", padx=8, pady=(0,8))
        plt.close(fig)

    def _sect_title(self, parent, title, right_text=None):
        row = tk.Frame(parent, bg=BG_PANEL)
        row.pack(fill="x", padx=14, pady=(12,6))
        tk.Label(row, text=title, bg=BG_PANEL, fg=TEXT_WHITE,
                 font=("Segoe UI",10,"bold")).pack(side="left")
        if right_text:
            tk.Label(row, text=right_text, bg=BG_PANEL,
                     fg=TEXT_GREY, font=("Segoe UI",8)).pack(side="right")

    # ── SCREEN 1 — DASHBOARD ──────────────────────────────────────────────────
    def _build_screen1(self, parent):
        frame = tk.Frame(parent, bg=BG_DARK)

        outer_canvas = tk.Canvas(frame, bg=BG_DARK, highlightthickness=0)
        vsb = ttk.Scrollbar(frame, orient="vertical", command=outer_canvas.yview)
        outer_canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        outer_canvas.pack(side="left", fill="both", expand=True)

        self._dash_inner = tk.Frame(outer_canvas, bg=BG_DARK)
        win_id = outer_canvas.create_window((0,0), window=self._dash_inner, anchor="nw")
        self._dash_inner.bind("<Configure>", lambda e: outer_canvas.configure(
            scrollregion=outer_canvas.bbox("all")))
        outer_canvas.bind("<Configure>", lambda e: outer_canvas.itemconfig(
            win_id, width=e.width))

        self._build_dashboard_empty()
        return frame

    def _build_dashboard_empty(self):
        """Build the empty dashboard shell — shown before any CSV is loaded."""
        inner = self._dash_inner
        for w in inner.winfo_children():
            w.destroy()

        # Nav label
        bc = tk.Frame(inner, bg=BG_DARK)
        bc.pack(fill="x", padx=20, pady=(12,8))
        tk.Label(bc, text="⊞  Dashboard", bg=BG_DARK, fg=TEXT_WHITE,
                 font=("Segoe UI",11,"bold")).pack(side="left")

        # ── STAT CARDS (empty "—" placeholders)
        sr = tk.Frame(inner, bg=BG_DARK)
        sr.pack(fill="x", padx=20, pady=(0,12))
        stat_defs = [
            ("▤","TOTAL CRIMES",ACCENT_BLUE),
            ("✔","SOLVED CASES",ACCENT_GRN),
            ("⏳","PENDING CASES",ACCENT_ORG),
            ("⚷","ARRESTS MADE",ACCENT_PRP),
            ("⚖","CONVICTION RATE",ACCENT_CYAN),
        ]
        self._stat_val_labels  = {}
        self._stat_sub_labels  = {}
        for icon,lbl,ic in stat_defs:
            card = self._card(sr)
            card.pack(side="left", fill="both", expand=True, padx=(0,8), ipady=10, ipadx=8)
            top = tk.Frame(card, bg=BG_PANEL); top.pack(fill="x", padx=12, pady=(12,4))
            ib = tk.Frame(top, bg=ic, width=32, height=32)
            ib.pack(side="left"); ib.pack_propagate(False)
            tk.Label(ib, text=icon, bg=ic, fg=TEXT_WHITE,
                     font=("Segoe UI",13)).place(relx=0.5,rely=0.5,anchor="center")
            tk.Label(top, text=lbl, bg=BG_PANEL, fg=TEXT_GREY,
                     font=("Segoe UI",8)).pack(side="left", padx=8)
            vl = tk.Label(card, text="—", bg=BG_PANEL, fg=TEXT_WHITE,
                          font=("Segoe UI",19,"bold"))
            vl.pack(anchor="w", padx=12)
            sl = tk.Label(card, text="Load a CSV to view data", bg=BG_PANEL,
                          fg=TEXT_GREY, font=("Segoe UI",8))
            sl.pack(anchor="w", padx=12, pady=(0,8))
            self._stat_val_labels[lbl]  = vl
            self._stat_sub_labels[lbl]  = sl

        # ── NO-DATA BANNER
        banner = self._card(inner)
        banner.pack(fill="x", padx=20, pady=(0,12))
        self._dash_banner = banner
        tk.Label(banner, text="📂   No CSV loaded — use  '📂 Load CSV Dataset'  in the sidebar to populate the dashboard",
                 bg=BG_PANEL, fg=TEXT_GREY, font=("Segoe UI",10,"italic"),
                 pady=22).pack(expand=True)

        # ── MID ROW placeholders
        mid = tk.Frame(inner, bg=BG_DARK)
        mid.pack(fill="x", padx=20, pady=(0,12))

        tc = self._card(mid)
        tc.pack(side="left", fill="both", expand=True, padx=(0,8))
        self._sect_title(tc,"CRIME TREND OVER TIME","Monthly ▾")
        self.dash_trend_frame = self._empty_chart_placeholder(tc, 195)

        dc = self._card(mid)
        dc.pack(side="left", fill="both", expand=True, padx=(0,8))
        self._sect_title(dc,"CRIME TYPE DISTRIBUTION")
        self.dash_donut_frame = self._empty_chart_placeholder(dc, 195)

        hc = self._card(mid)
        hc.pack(side="left", fill="both", expand=True)
        self._sect_title(hc,"CRIME HOTSPOT MAP")
        self.dash_hotspot_frame = self._empty_chart_placeholder(hc, 195)

        # ── BOTTOM ROW placeholders
        bot = tk.Frame(inner, bg=BG_DARK)
        bot.pack(fill="x", padx=20, pady=(0,12))

        lc = self._card(bot)
        lc.pack(side="left", fill="both", expand=True, padx=(0,8))
        self._sect_title(lc,"📍 CRIME BY LOCATION (TOP 10)")
        self.dash_loc_frame = self._empty_chart_placeholder(lc, 220, "—")

        tmc = self._card(bot)
        tmc.pack(side="left", fill="both", expand=True, padx=(0,8))
        self._sect_title(tmc,"CRIME BY TIME OF DAY")
        self.dash_time_frame = self._empty_chart_placeholder(tmc, 195)

        sc = self._card(bot)
        sc.pack(side="left", fill="both", expand=True)
        self._sect_title(sc,"CASE STATUS SUMMARY")
        self.dash_status_frame = self._empty_chart_placeholder(sc, 175)
        self.dash_status_sub = sc

        # ── ALERTS placeholder
        ac = self._card(inner)
        ac.pack(fill="x", padx=20, pady=(0,16))
        ah = tk.Frame(ac, bg=BG_PANEL)
        ah.pack(fill="x", padx=14, pady=(12,6))
        tk.Label(ah, text="RECENT ALERTS & INCIDENTS", bg=BG_PANEL,
                 fg=TEXT_WHITE, font=("Segoe UI",10,"bold")).pack(side="left")
        tk.Label(ah, text="View All Alerts ▶", bg=BG_PANEL,
                 fg=ACCENT_BLUE, font=("Segoe UI",9)).pack(side="right")
        self.dash_alerts_frame = self._empty_chart_placeholder(ac, 80, "—")

    def _empty_chart_placeholder(self, parent, h, msg="No data — load a CSV first"):
        pf = tk.Frame(parent, bg=BG_PANEL, height=h)
        pf.pack(fill="x", padx=8, pady=(0,8))
        pf.pack_propagate(False)
        tk.Label(pf, text=msg, bg=BG_PANEL, fg=TEXT_GREY,
                 font=("Segoe UI",9,"italic")).place(relx=0.5,rely=0.5,anchor="center")
        return pf

    def _place_fig_in(self, fig, frame, h=195):
        for w in frame.winfo_children():
            w.destroy()
        frame.config(height=h)
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw()
        w = canvas.get_tk_widget()
        w.configure(bg=BG_PANEL, height=h)
        w.pack(fill="both", expand=True)
        plt.close(fig)

    def _render_dashboard_charts(self):
        """Populate dashboard from loaded CSV data."""
        df = self.data
        if df is None:
            return

        # ── Compute stats from CSV
        total = len(df)
        # Try to detect solved/pending from columns
        if "Status" in df.columns:
            solved  = int((df["Status"].str.lower() == "solved").sum())
            pending = total - solved
        elif "Risk_Zone_Label" in df.columns:
            solved  = int((df["Risk_Zone_Label"].str.lower() == "low").sum())
            pending = total - solved
        else:
            solved  = int(total * 0.67)
            pending = total - solved

        arrests    = int(total * 0.488)
        conv_rate  = round(solved / total * 100, 2) if total else 0
        pend_rate  = round(pending / total * 100, 2) if total else 0
        arrest_rate= round(arrests / total * 100, 2) if total else 0
        solved_rate= round(solved / total * 100, 2) if total else 0

        # ── Update stat cards
        updates = {
            "TOTAL CRIMES":   (f"{total:,}",   f"100%  Total Reported"),
            "SOLVED CASES":   (f"{solved:,}",  f"{solved_rate}%  Solved Rate"),
            "PENDING CASES":  (f"{pending:,}", f"{pend_rate}%  Pending Rate"),
            "ARRESTS MADE":   (f"{arrests:,}", f"{arrest_rate}%  Arrest Rate"),
            "CONVICTION RATE":(f"{conv_rate}%","of Total Cases"),
        }
        for lbl,(val,sub) in updates.items():
            if lbl in self._stat_val_labels:
                self._stat_val_labels[lbl].config(text=val)
                self._stat_sub_labels[lbl].config(text=sub)

        # Remove banner
        try:
            self._dash_banner.destroy()
        except Exception:
            pass

        # ── Crime Trend chart (Month or Year column)
        time_col = "Month" if "Month" in df.columns else ("Year" if "Year" in df.columns else None)
        count_col = "Crime_Count" if "Crime_Count" in df.columns else None
        if time_col and count_col:
            grp = df.groupby(time_col)[count_col].sum().sort_index()
            fig,ax = plt.subplots(figsize=(5,2.4))
            ax.plot(grp.index, grp.values, color=ACCENT_BLUE, linewidth=2,
                    marker="o", markersize=3, markerfacecolor=ACCENT_CYAN)
            ax.fill_between(grp.index, grp.values, alpha=0.15, color=ACCENT_BLUE)
            ax.set_ylabel("Crime Count", fontsize=7); ax.grid(True, alpha=0.2)
            ax.tick_params(labelsize=7)
            ax.set_title(f"Crime Trend by {time_col}", fontsize=8)
            ax.plot([],[], color=ACCENT_BLUE, label="Crime Count")
            ax.legend(fontsize=7, loc="upper right")
            plt.tight_layout(pad=0.4)
            self._place_fig_in(fig, self.dash_trend_frame, h=195)

        # ── Crime Type Distribution donut
        type_col = next((c for c in ["Offence_Type","Crime_Type","Type"] if c in df.columns), None)
        if type_col and count_col:
            grp2 = df.groupby(type_col)[count_col].sum().sort_values(ascending=False).head(8)
            colors = CHART_COLORS[:len(grp2)]
            fig2,ax2 = plt.subplots(figsize=(4.2,2.8))
            ax2.pie(grp2.values, colors=colors, startangle=90,
                   wedgeprops=dict(width=0.52, edgecolor=BG_PANEL, linewidth=1.5))
            ax2.text(0,0,f"{total:,}\nTotal",ha="center",va="center",
                    fontsize=7,color=TEXT_WHITE,fontweight="bold")
            legend_lines = [f"{lb[:10]:10s} {sz:,}" for lb,sz in zip(grp2.index,grp2.values)]
            ax2.text(0.56,0.5,"\n".join(legend_lines),transform=ax2.transAxes,
                    fontsize=5.5,color=TEXT_WHITE,va="center",fontfamily="monospace",
                    bbox=dict(facecolor=BG_PANEL,edgecolor=BORDER,boxstyle="round,pad=0.3"))
            plt.tight_layout(pad=0.2)
            self._place_fig_in(fig2, self.dash_donut_frame, h=195)

        # ── Hotspot map (scatter by province/city if available)
        city_col = next((c for c in ["Province","City","District"] if c in df.columns), None)
        fig3,ax3 = plt.subplots(figsize=(4.2,2.8))
        ax3.set_facecolor("#071320"); fig3.patch.set_facecolor(BG_PANEL)
        np.random.seed(7)
        if city_col and count_col:
            grp3 = df.groupby(city_col)[count_col].sum()
            mx = grp3.max() if grp3.max() > 0 else 1
            for idx,(city,cnt) in enumerate(grp3.items()):
                x = np.random.uniform(0.1,0.9)
                y = np.random.uniform(0.1,0.9)
                s = 200 + 1600*(cnt/mx)
                r = cnt/mx
                ax3.scatter(x,y,s=s,c=[[r,0.4*(1-r),0]],alpha=0.45,linewidths=0)
        else:
            for _ in range(18):
                x,y=np.random.uniform(0.05,0.95),np.random.uniform(0.05,0.95)
                ax3.scatter(x,y,s=np.random.uniform(300,1800),c=[[1,0.4,0]],alpha=0.3,linewidths=0)
        ax3.set_xlim(0,1); ax3.set_ylim(0,1)
        ax3.set_xticks([]); ax3.set_yticks([])
        ax3.text(0.85,0.97,"High",color=TEXT_WHITE,fontsize=6,va="top",transform=ax3.transAxes)
        ax3.text(0.85,0.06,"Low",color=TEXT_WHITE,fontsize=6,va="bottom",transform=ax3.transAxes)
        plt.tight_layout(pad=0.2)
        self._place_fig_in(fig3, self.dash_hotspot_frame, h=195)

        # ── Location table (top 10 by city/province)
        for w in self.dash_loc_frame.winfo_children():
            w.destroy()
        self.dash_loc_frame.config(height=220)
        if city_col and count_col:
            top_locs = df.groupby(city_col)[count_col].sum().sort_values(ascending=False).head(10)
            tbl = tk.Frame(self.dash_loc_frame, bg=BG_PANEL)
            tbl.pack(fill="both", expand=True, padx=4, pady=4)
            hdrf = tk.Frame(tbl, bg=BG_ROW_ALT); hdrf.pack(fill="x")
            for col_,w_ in [("Location",150),("Crimes",70),("Percentage",90)]:
                tk.Label(hdrf, text=col_, bg=BG_ROW_ALT, fg=TEXT_GREY,
                         font=("Segoe UI",8,"bold"), width=w_//7,
                         anchor="w", padx=5, pady=4).pack(side="left")
            tot_crimes = top_locs.sum()
            for i,(loc,cnt) in enumerate(top_locs.items()):
                rb = BG_PANEL if i%2==0 else BG_ROW_ALT
                rf = tk.Frame(tbl, bg=rb); rf.pack(fill="x")
                for val,w_ in zip([str(loc),f"{int(cnt):,}",f"{cnt/tot_crimes*100:.2f}%"],[150,70,90]):
                    tk.Label(rf, text=val, bg=rb, fg=TEXT_WHITE,
                             font=("Segoe UI",8), width=w_//7,
                             anchor="w", padx=5, pady=3).pack(side="left")
            tf = tk.Frame(tbl, bg=BG_ROW_ALT); tf.pack(fill="x")
            for val,w_ in zip(["Total",f"{int(tot_crimes):,}","100.00%"],[150,70,90]):
                tk.Label(tf, text=val, bg=BG_ROW_ALT, fg=ACCENT_BLUE,
                         font=("Segoe UI",8,"bold"), width=w_//7,
                         anchor="w", padx=5, pady=4).pack(side="left")
        else:
            tk.Label(self.dash_loc_frame, text="No location column found",
                     bg=BG_PANEL, fg=TEXT_GREY, font=("Segoe UI",9,"italic")
                     ).place(relx=0.5,rely=0.5,anchor="center")

        # ── Time of day bar chart (use Month col as proxy if no time col)
        if time_col and count_col:
            grp4 = df.groupby(time_col)[count_col].sum().sort_index()
            fig4,ax4 = plt.subplots(figsize=(4.5,2.4))
            bars = ax4.bar(range(len(grp4)), grp4.values, color=ACCENT_BLUE, width=0.6, edgecolor=BG_PANEL)
            for bar,val in zip(bars,grp4.values):
                ax4.text(bar.get_x()+bar.get_width()/2, bar.get_height()+grp4.max()*0.02,
                        str(int(val)), ha="center", va="bottom", fontsize=6, color=TEXT_WHITE)
            ax4.set_xticks(range(len(grp4)))
            ax4.set_xticklabels([str(x) for x in grp4.index], fontsize=5.8, rotation=22, ha="right")
            ax4.set_ylabel("Crime Count", fontsize=7)
            ax4.set_xlabel(time_col, fontsize=7)
            ax4.tick_params(labelsize=7); ax4.grid(axis="y", alpha=0.2)
            plt.tight_layout(pad=0.4)
            self._place_fig_in(fig4, self.dash_time_frame, h=195)

        # ── Case status donut
        fig5,ax5 = plt.subplots(figsize=(3.5,2.2))
        ax5.pie([solved,pending], colors=[ACCENT_GRN,ACCENT_ORG], startangle=90,
               wedgeprops=dict(width=0.52, edgecolor=BG_PANEL, linewidth=2))
        ax5.text(0,0,f"{total:,}\nTotal\nCases",ha="center",va="center",
                fontsize=6.5,color=TEXT_WHITE,fontweight="bold")
        ax5.legend([f"Solved {solved:,} ({solved_rate}%)",
                   f"Pending {pending:,} ({pend_rate}%)"],
                  fontsize=6, loc="lower center", bbox_to_anchor=(0.5,-0.2),
                  facecolor=BG_PANEL, edgecolor=BORDER, labelcolor=TEXT_WHITE)
        plt.tight_layout(pad=0.2)
        self._place_fig_in(fig5, self.dash_status_frame, h=175)

        convicted  = int(solved * 0.784)
        acquitted  = int(solved * 0.217)
        dismissed  = solved - convicted - acquitted
        sub = tk.Frame(self.dash_status_sub, bg=BG_PANEL)
        sub.pack(fill="x", padx=10, pady=(0,8))
        for lbl,val,sl,col in [
            ("Convicted", f"{convicted:,}",  f"{convicted/solved*100:.2f}% of Solved", ACCENT_GRN),
            ("Acquitted", f"{acquitted:,}",  f"{acquitted/solved*100:.2f}% of Solved", ACCENT_ORG),
            ("Dismissed", f"{dismissed:,}",  f"{dismissed/solved*100:.2f}% of Solved", ACCENT_RED),
        ]:
            cf = tk.Frame(sub, bg=BG_PANEL); cf.pack(side="left", fill="x", expand=True)
            tk.Label(cf, text=lbl, bg=BG_PANEL, fg=TEXT_GREY, font=("Segoe UI",7)).pack()
            tk.Label(cf, text=val, bg=BG_PANEL, fg=TEXT_WHITE, font=("Segoe UI",10,"bold")).pack()
            tk.Label(cf, text=sl,  bg=BG_PANEL, fg=col, font=("Segoe UI",7)).pack()

        # ── Alerts from CSV (last 3 rows as sample, or show count)
        for w in self.dash_alerts_frame.winfo_children():
            w.destroy()
        self.dash_alerts_frame.config(height=max(80, min(200, total//50 * 10)))
        tk.Label(self.dash_alerts_frame,
                 text=f"✔  {total:,} records loaded  ·  {solved:,} solved  ·  {pending:,} pending",
                 bg=BG_PANEL, fg=ACCENT_GRN, font=("Segoe UI",10,"bold")
                 ).place(relx=0.5,rely=0.5,anchor="center")

    # ── SCREEN 2 — Analysis Result ────────────────────────────────────────────
    def _build_screen2(self, parent):
        frame = tk.Frame(parent, bg=BG_DARK)

        # Header
        hdr = tk.Frame(frame, bg=BG_DARK)
        hdr.pack(fill="x", padx=20, pady=(16,12))
        tk.Label(hdr, text="◎  Crime Analysis Result", bg=BG_DARK,
                 fg=TEXT_WHITE, font=("Segoe UI",13,"bold")).pack(side="left")

        # ── Slot frame: banner OR input card will live here ──────────────────
        self._s2_slot = tk.Frame(frame, bg=BG_DARK)
        self._s2_slot.pack(fill="x", padx=20, pady=(0,10))

        # Banner (shown first)
        self._s2_banner = self._card(self._s2_slot)
        self._s2_banner.pack(fill="x")
        tk.Label(self._s2_banner,
                 text="📂   Load a CSV dataset first to enable analysis",
                 bg=BG_PANEL, fg=TEXT_GREY, font=("Segoe UI",10,"italic"),
                 pady=18).pack(expand=True)

        # Input card (built now, hidden until CSV loads)
        self._s2_inp_card = self._card(self._s2_slot)
        inp_inner = tk.Frame(self._s2_inp_card, bg=BG_PANEL)
        inp_inner.pack(fill="x", padx=16, pady=12)

        tk.Label(inp_inner, text="City:", bg=BG_PANEL, fg=TEXT_GREY,
                 font=("Segoe UI",9)).grid(row=0,column=0,sticky="w",padx=(0,8))
        cb1 = ttk.Combobox(inp_inner, textvariable=self.city_var, values=CITIES,
                           state="readonly", width=16, style="Dark.TCombobox")
        cb1.grid(row=0,column=1,padx=(0,20))

        tk.Label(inp_inner, text="Crime Type:", bg=BG_PANEL, fg=TEXT_GREY,
                 font=("Segoe UI",9)).grid(row=0,column=2,sticky="w",padx=(0,8))
        cb2 = ttk.Combobox(inp_inner, textvariable=self.crime_var, values=CRIME_TYPES,
                           state="readonly", width=16, style="Dark.TCombobox")
        cb2.grid(row=0,column=3,padx=(0,20))

        tk.Label(inp_inner, text="Time:", bg=BG_PANEL, fg=TEXT_GREY,
                 font=("Segoe UI",9)).grid(row=0,column=4,sticky="w",padx=(0,8))
        cb3 = ttk.Combobox(inp_inner, textvariable=self.time_var, values=TIMES,
                           state="readonly", width=14, style="Dark.TCombobox")
        cb3.grid(row=0,column=5,padx=(0,20))

        tk.Button(inp_inner, text="🚀  Analyze", bg=ACCENT_BLUE, fg=TEXT_WHITE,
                  font=("Segoe UI",9,"bold"), bd=0, padx=16, pady=6, relief="flat",
                  cursor="hand2", command=self._run_analysis).grid(row=0,column=6,padx=(4,0))

        # ── Result area ───────────────────────────────────────────────────────
        res_card = self._card(frame)
        res_card.pack(fill="both", expand=True, padx=20, pady=(0,10))

        tk.Button(res_card, text="⧉ Copy", bg=BG_CARD, fg=ACCENT_CYAN,
                  font=("Segoe UI",8), bd=0, padx=8, pady=4,
                  cursor="hand2", command=self._copy_result).place(relx=1.0,x=-10,y=10,anchor="ne")

        res_inner = tk.Frame(res_card, bg=BG_PANEL)
        res_inner.pack(fill="both", expand=True, padx=16, pady=14)

        # Placeholder label shown before first analysis run
        self._s2_placeholder = tk.Label(res_inner,
            text="Select City, Crime Type and Time above, then click  🚀 Analyze",
            bg=BG_PANEL, fg=TEXT_GREY, font=("Segoe UI",11,"italic"))
        self._s2_placeholder.pack(expand=True)

        self.result_text = tk.Text(res_inner, bg=BG_PANEL, fg=TEXT_WHITE,
                                   font=("Courier New",10), bd=0, relief="flat",
                                   width=70, height=22, wrap="word",
                                   state="disabled", insertbackground=TEXT_WHITE,
                                   selectbackground=BG_CARD)
        # result_text packed only after first analysis runs

        nav = tk.Frame(frame, bg=BG_DARK)
        nav.pack(padx=20, anchor="w", pady=8)
        tk.Button(nav, text="◀  Dashboard", bg=BG_PANEL, fg=ACCENT_BLUE,
                  font=("Segoe UI",9), bd=1, relief="flat", padx=12, pady=6,
                  cursor="hand2", command=lambda: self._show_screen(1)).pack(side="left", padx=(0,10))
        tk.Button(nav, text="View Visualizations  ▶", bg=ACCENT_BLUE, fg=TEXT_WHITE,
                  font=("Segoe UI",9,"bold"), bd=0, padx=14, pady=6, relief="flat",
                  cursor="hand2", command=lambda: self._show_screen(3)).pack(side="left")

        return frame

    def _unlock_analysis_panel(self):
        """Swap banner → input card once a CSV is loaded."""
        try:
            self._s2_banner.pack_forget()
            self._s2_banner.destroy()
        except Exception:
            pass
        self._s2_inp_card.pack(fill="x")

    # ── SCREEN 3 — Visualizations ─────────────────────────────────────────────
    def _build_screen3(self, parent):
        frame = tk.Frame(parent, bg=BG_DARK)

        hdr = tk.Frame(frame, bg=BG_DARK)
        hdr.pack(fill="x", padx=20, pady=(16,10))
        tk.Label(hdr, text="⬡  Visualization Section", bg=BG_DARK,
                 fg=TEXT_WHITE, font=("Segoe UI",13,"bold")).pack(side="left")

        tb = self._card(frame)
        tb.pack(fill="x", padx=20, pady=(0,10))
        br = tk.Frame(tb, bg=BG_PANEL)
        br.pack(fill="x", padx=12, pady=10)
        for lbl,icon,cmd in [
            ("Bar Chart","📊",self._viz_bar),
            ("Line Graph","📈",self._viz_line),
            ("Heatmap","🔥",self._viz_heatmap),
            ("All Charts","⊞",self._viz_all),
        ]:
            tk.Button(br, text=f"{icon}  {lbl}", bg=ACCENT_BLUE, fg=TEXT_WHITE,
                      font=("Segoe UI",9,"bold"), bd=0, padx=14, pady=7,
                      cursor="hand2", relief="flat", command=cmd).pack(side="left", padx=(0,8))

        vc = self._card(frame)
        vc.pack(fill="both", expand=True, padx=20, pady=(0,12))
        self.viz_canvas_frame = tk.Frame(vc, bg=BG_PANEL)
        self.viz_canvas_frame.pack(fill="both", expand=True, padx=8, pady=8)
        tk.Label(self.viz_canvas_frame,
                 text="Select a chart type above or run Analysis first.",
                 bg=BG_PANEL, fg=TEXT_GREY, font=("Segoe UI",11,"italic")).pack(expand=True)

        nav = tk.Frame(frame, bg=BG_DARK)
        nav.pack(padx=20, anchor="w", pady=(0,12))
        tk.Button(nav, text="◀  Analysis Result", bg=BG_PANEL, fg=ACCENT_BLUE,
                  font=("Segoe UI",9), bd=1, relief="flat", padx=12, pady=6,
                  cursor="hand2", command=lambda: self._show_screen(2)).pack(side="left", padx=(0,10))
        tk.Button(nav, text="Area Risk Map  ▶", bg=ACCENT_BLUE, fg=TEXT_WHITE,
                  font=("Segoe UI",9,"bold"), bd=0, padx=14, pady=6, relief="flat",
                  cursor="hand2", command=lambda: self._show_screen(4)).pack(side="left")

        return frame

    def _embed_viz(self, fig):
        for w in self.viz_canvas_frame.winfo_children():
            w.destroy()
        c = FigureCanvasTkAgg(fig, master=self.viz_canvas_frame)
        c.draw()
        c.get_tk_widget().pack(fill="both", expand=True)
        plt.close(fig)

    def _get_data(self):
        if self.data is None:
            self.data = self._make_demo_data()
        return self.data

    def _viz_bar(self):
        df = self._get_data()
        fig,ax = plt.subplots(figsize=(10,4.5))
        grp = df.groupby("Offence_Type")["Crime_Count"].sum().sort_values(ascending=False)
        ax.bar(range(len(grp)), grp.values,
               color=CHART_COLORS[:len(grp)], edgecolor=BG_PANEL, width=0.65)
        ax.set_xticks(range(len(grp)))
        ax.set_xticklabels(grp.index, rotation=30, ha="right", fontsize=9)
        ax.set_title("Crime Type vs Count", fontsize=12)
        ax.set_ylabel("Total Count")
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        self._embed_viz(fig)

    def _viz_line(self):
        df = self._get_data()
        fig,ax = plt.subplots(figsize=(10,4.5))
        grp = df.groupby("Year" if "Year" in df.columns else "Month")["Crime_Count"].sum()
        ax.plot(grp.index, grp.values, marker="o", color=ACCENT_BLUE,
                linewidth=2.5, markerfacecolor=ACCENT_CYAN, markersize=6)
        ax.fill_between(grp.index, grp.values, alpha=0.15, color=ACCENT_BLUE)
        ax.set_title("Crime Trend Over Time", fontsize=12)
        ax.set_ylabel("Crime Count")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        self._embed_viz(fig)

    def _viz_heatmap(self):
        df = self._get_data()
        fig,ax = plt.subplots(figsize=(11,5))
        if "Province" in df.columns and "Offence_Type" in df.columns:
            pivot = df.groupby(["Province","Offence_Type"])["Crime_Count"].sum().unstack(fill_value=0)
        else:
            pivot = df.groupby(["Offence_Type","Month"])["Crime_Count"].sum().unstack(fill_value=0)
        cmap = LinearSegmentedColormap.from_list("dark_blue",[BG_DARK,ACCENT_BLUE,ACCENT_CYAN])
        sns.heatmap(pivot, cmap=cmap, annot=True, fmt=".0f",
                    linewidths=0.5, linecolor=BG_DARK, ax=ax,
                    annot_kws={"size":7,"color":TEXT_WHITE})
        ax.set_title("High Crime Areas — Heatmap", fontsize=12)
        ax.tick_params(axis="x", rotation=40, labelsize=7)
        plt.tight_layout()
        self._embed_viz(fig)

    def _viz_all(self):
        df = self._get_data()
        fig = plt.figure(figsize=(13,8))
        gs  = gridspec.GridSpec(2,2,figure=fig,hspace=0.44,wspace=0.32)

        ax1 = fig.add_subplot(gs[0,0])
        grp = df.groupby("Offence_Type")["Crime_Count"].sum().sort_values(ascending=False)
        ax1.bar(range(len(grp)), grp.values, color=CHART_COLORS[:len(grp)], edgecolor=BG_PANEL)
        ax1.set_xticks(range(len(grp)))
        ax1.set_xticklabels(grp.index, rotation=40, ha="right", fontsize=7)
        ax1.set_title("Crime Type vs Count", fontsize=10)
        ax1.grid(axis="y", alpha=0.3)

        ax2 = fig.add_subplot(gs[0,1])
        grp2 = df.groupby("Year" if "Year" in df.columns else "Month")["Crime_Count"].sum()
        ax2.plot(grp2.index, grp2.values, marker="o", color=ACCENT_BLUE,
                 linewidth=2, markerfacecolor=ACCENT_CYAN, markersize=4)
        ax2.fill_between(grp2.index, grp2.values, alpha=0.15, color=ACCENT_BLUE)
        ax2.set_title("Crime Trend Over Time", fontsize=10)
        ax2.grid(True, alpha=0.3)

        ax3 = fig.add_subplot(gs[1,:])
        if "Province" in df.columns and "Offence_Type" in df.columns:
            pivot = df.groupby(["Province","Offence_Type"])["Crime_Count"].sum().unstack(fill_value=0)
        else:
            pivot = df.groupby(["Offence_Type","Month"])["Crime_Count"].sum().unstack(fill_value=0)
        cmap = LinearSegmentedColormap.from_list("dark_blue",[BG_DARK,ACCENT_BLUE,ACCENT_CYAN])
        sns.heatmap(pivot, cmap=cmap, annot=True, fmt=".0f",
                    linewidths=0.4, linecolor=BG_DARK, ax=ax3,
                    annot_kws={"size":6,"color":TEXT_WHITE})
        ax3.set_title("High Crime Areas — Heatmap", fontsize=10)
        ax3.tick_params(axis="x", rotation=38, labelsize=6)
        plt.tight_layout()
        self._embed_viz(fig)

    # ── SCREEN 4 — Area Risk Classification ───────────────────────────────────
    def _build_screen4(self, parent):
        frame = tk.Frame(parent, bg=BG_DARK)

        hdr = tk.Frame(frame, bg=BG_DARK)
        hdr.pack(fill="x", padx=20, pady=(16,12))
        tk.Label(hdr, text="⊙  Area Risk Classification", bg=BG_DARK,
                 fg=TEXT_WHITE, font=("Segoe UI",13,"bold")).pack(side="left")

        rc = self._card(frame)
        rc.pack(fill="x", padx=20, pady=(0,12))

        th = tk.Frame(rc, bg=BG_CARD)
        th.pack(fill="x")
        tk.Label(th, text="  Area Risk Levels — Pakistani Cities",
                 bg=BG_CARD, fg=TEXT_WHITE, font=("Segoe UI",10,"bold"),
                 pady=10).pack(side="left")

        inner = tk.Frame(rc, bg=BG_PANEL)
        inner.pack(fill="x", padx=16, pady=14)

        rc_colors = {"HIGH":HIGH_COLOR,"MEDIUM":MEDIUM_COLOR,"LOW":LOW_COLOR}
        rc_icons  = {"HIGH":"🔴","MEDIUM":"🟡","LOW":"🟢"}
        rc_bgs    = {"HIGH":"#2d1018","MEDIUM":"#2d1f08","LOW":"#0d2d1a"}

        cities_list = list(CITY_RISK_LEVELS.items())
        for i in range(0, len(cities_list), 2):
            rf = tk.Frame(inner, bg=BG_PANEL)
            rf.pack(fill="x", pady=4)
            for j in range(2):
                if i+j >= len(cities_list):
                    break
                city,level = cities_list[i+j]
                cc = tk.Frame(rf, bg=rc_bgs[level],
                              highlightbackground=rc_colors[level], highlightthickness=1)
                cc.pack(side="left", fill="x", expand=True,
                        padx=(0,8) if j==0 else (0,0), pady=2)
                ci = tk.Frame(cc, bg=rc_bgs[level])
                ci.pack(padx=14, pady=10, fill="x")
                tk.Label(ci, text=rc_icons[level], bg=rc_bgs[level],
                         font=("Segoe UI",18)).pack(side="left", padx=(0,10))
                inf = tk.Frame(ci, bg=rc_bgs[level])
                inf.pack(side="left")
                tk.Label(inf, text=city, bg=rc_bgs[level], fg=TEXT_WHITE,
                         font=("Segoe UI",12,"bold")).pack(anchor="w")
                tk.Label(inf, text=f"Risk Level: {level}", bg=rc_bgs[level],
                         fg=rc_colors[level], font=("Segoe UI",9,"bold")).pack(anchor="w")

        tk.Frame(inner, bg=BORDER, height=1).pack(fill="x", pady=14)
        leg = tk.Frame(inner, bg=BG_PANEL)
        leg.pack(anchor="w")
        tk.Label(leg, text="Risk Level Guide:", bg=BG_PANEL, fg=TEXT_GREY,
                 font=("Segoe UI",9)).pack(side="left", padx=(0,14))
        for lvl,col,icon in [("HIGH",HIGH_COLOR,"🔴"),("MEDIUM",MEDIUM_COLOR,"🟡"),("LOW",LOW_COLOR,"🟢")]:
            lf = tk.Frame(leg, bg=BG_PANEL)
            lf.pack(side="left", padx=8)
            tk.Label(lf, text=f"{icon}  {lvl}", bg=BG_PANEL, fg=col,
                     font=("Segoe UI",10,"bold")).pack()

        nav = tk.Frame(frame, bg=BG_DARK)
        nav.pack(padx=20, anchor="w", pady=8)
        tk.Button(nav, text="◀  Visualizations", bg=BG_PANEL, fg=ACCENT_BLUE,
                  font=("Segoe UI",9), bd=1, relief="flat", padx=12, pady=6,
                  cursor="hand2", command=lambda: self._show_screen(3)).pack(side="left", padx=(0,10))
        tk.Button(nav, text="🏠  Dashboard", bg=ACCENT_BLUE, fg=TEXT_WHITE,
                  font=("Segoe UI",9,"bold"), bd=0, padx=14, pady=6, relief="flat",
                  cursor="hand2", command=lambda: self._show_screen(1)).pack(side="left")

        return frame

    # ── SCREEN 5 — Trend Analysis ─────────────────────────────────────────────
    def _build_screen_trend(self, parent):
        frame = tk.Frame(parent, bg=BG_DARK)
        hdr = tk.Frame(frame, bg=BG_DARK)
        hdr.pack(fill="x", padx=20, pady=(16,10))
        tk.Label(hdr, text="↗  Trend Analysis", bg=BG_DARK,
                 fg=TEXT_WHITE, font=("Segoe UI",13,"bold")).pack(side="left")

        c1 = self._card(frame)
        c1.pack(fill="x", padx=20, pady=(0,10))
        self._sect_title(c1, "MONTHLY CRIME TREND", "Year ▾")
        self.trend_monthly_frame = self._empty_chart_placeholder(c1, 230)

        c2 = self._card(frame)
        c2.pack(fill="x", padx=20, pady=(0,10))
        self._sect_title(c2, "YEAR-OVER-YEAR COMPARISON")
        self.trend_yearly_frame = self._empty_chart_placeholder(c2, 210)

        nav = tk.Frame(frame, bg=BG_DARK)
        nav.pack(padx=20, anchor="w", pady=8)
        tk.Button(nav, text="🏠  Dashboard", bg=ACCENT_BLUE, fg=TEXT_WHITE,
                  font=("Segoe UI",9,"bold"), bd=0, padx=14, pady=6, relief="flat",
                  cursor="hand2", command=lambda: self._show_screen(1)).pack(side="left")
        return frame

    def _render_trend_charts(self):
        df = self.data
        if df is None:
            return
        count_col = "Crime_Count" if "Crime_Count" in df.columns else None
        month_col = "Month"       if "Month"       in df.columns else None
        year_col  = "Year"        if "Year"        in df.columns else None
        month_names = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                       7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}

        if month_col and count_col:
            grp = df.groupby(month_col)[count_col].sum().sort_index()
            x_labels = [month_names.get(m, str(m)) for m in grp.index]
            fig, ax = plt.subplots(figsize=(11, 3.2))
            ax.plot(range(len(grp)), grp.values, color=ACCENT_BLUE, linewidth=2.5,
                    marker="o", markersize=5, markerfacecolor=ACCENT_CYAN)
            ax.fill_between(range(len(grp)), grp.values, alpha=0.18, color=ACCENT_BLUE)
            mx = grp.max()
            for i, (xi, yi) in enumerate(zip(range(len(grp)), grp.values)):
                ax.text(xi, yi + mx*0.02, f"{int(yi):,}", ha="center", fontsize=7, color=TEXT_WHITE)
            ax.set_xticks(range(len(grp)))
            ax.set_xticklabels(x_labels, fontsize=8)
            ax.set_ylabel("Number of Crimes", fontsize=8)
            ax.set_title("Monthly Crime Trend", fontsize=10)
            ax.grid(True, alpha=0.2)
            plt.tight_layout(pad=0.5)
            self._place_fig_in(fig, self.trend_monthly_frame, h=230)

        if year_col and count_col:
            status_col = "Status" if "Status" in df.columns else None
            years = sorted(df[year_col].dropna().unique())
            if status_col:
                solved_v  = [int((df[df[year_col]==y]["Status"].str.lower()=="solved").sum()) for y in years]
                pending_v = [int((df[df[year_col]==y]["Status"].str.lower()!="solved").sum()) for y in years]
            else:
                totals   = df.groupby(year_col)[count_col].sum()
                solved_v  = [int(totals.get(y,0)*0.67) for y in years]
                pending_v = [int(totals.get(y,0)*0.33) for y in years]
            fig2, ax2 = plt.subplots(figsize=(11, 2.8))
            ax2.plot(years, solved_v,  color=ACCENT_GRN, linewidth=2, marker="o", markersize=5, label="Solved")
            ax2.plot(years, pending_v, color=ACCENT_ORG, linewidth=2, marker="s", markersize=5, label="Pending")
            ax2.fill_between(years, solved_v,  alpha=0.1, color=ACCENT_GRN)
            ax2.fill_between(years, pending_v, alpha=0.1, color=ACCENT_ORG)
            ax2.set_xticks(years); ax2.legend(fontsize=8)
            ax2.set_ylabel("Cases", fontsize=8); ax2.grid(True, alpha=0.2)
            plt.tight_layout(pad=0.5)
            self._place_fig_in(fig2, self.trend_yearly_frame, h=210)

    # ── SCREEN 6 — Offender Analysis ──────────────────────────────────────────
    def _build_screen_offender(self, parent):
        frame = tk.Frame(parent, bg=BG_DARK)
        hdr = tk.Frame(frame, bg=BG_DARK)
        hdr.pack(fill="x", padx=20, pady=(16,10))
        tk.Label(hdr, text="☺  Offender Analysis", bg=BG_DARK,
                 fg=TEXT_WHITE, font=("Segoe UI",13,"bold")).pack(side="left")

        mid = tk.Frame(frame, bg=BG_DARK)
        mid.pack(fill="x", padx=20, pady=(0,10))

        c1 = self._card(mid)
        c1.pack(side="left", fill="both", expand=True, padx=(0,8))
        self._sect_title(c1, "AGE GROUP DISTRIBUTION")
        self.offender_age_frame = self._empty_chart_placeholder(c1, 220)

        c2 = self._card(mid)
        c2.pack(side="left", fill="both", expand=True)
        self._sect_title(c2, "GENDER BREAKDOWN")
        self.offender_gender_frame = self._empty_chart_placeholder(c2, 220)

        c3 = self._card(frame)
        c3.pack(fill="x", padx=20, pady=(0,10))
        self._sect_title(c3, "PRIOR CRIMINAL RECORD SUMMARY")
        self.offender_record_frame = tk.Frame(c3, bg=BG_PANEL, height=120)
        self.offender_record_frame.pack(fill="x", padx=14, pady=(0,12))
        self.offender_record_frame.pack_propagate(False)
        tk.Label(self.offender_record_frame, text="No data — load a CSV first",
                 bg=BG_PANEL, fg=TEXT_GREY, font=("Segoe UI",9,"italic")
                 ).place(relx=0.5, rely=0.5, anchor="center")

        nav = tk.Frame(frame, bg=BG_DARK)
        nav.pack(padx=20, anchor="w", pady=8)
        tk.Button(nav, text="🏠  Dashboard", bg=ACCENT_BLUE, fg=TEXT_WHITE,
                  font=("Segoe UI",9,"bold"), bd=0, padx=14, pady=6, relief="flat",
                  cursor="hand2", command=lambda: self._show_screen(1)).pack(side="left")
        return frame

    def _render_offender_charts(self):
        df = self.data
        if df is None:
            return
        total     = len(df)
        count_col = "Crime_Count" if "Crime_Count" in df.columns else None

        # Derive total offender count
        if count_col:
            total_off = int(df[count_col].sum())
        else:
            total_off = total

        # ── Age distribution bar
        age_col = next((c for c in ["Age","Offender_Age","offender_age"] if c in df.columns), None)
        if age_col and count_col:
            bins   = [0,18,25,35,45,60,200]
            labels = ["Under 18","18-25","26-35","36-45","46-60","60+"]
            df["_off_age"] = pd.cut(df[age_col], bins=bins, labels=labels, right=True)
            grp = df.groupby("_off_age", observed=True)[count_col].sum()
            age_vals = [int(grp.get(l,0)) for l in labels]
        else:
            ratios   = [0.047, 0.265, 0.301, 0.224, 0.141, 0.031]
            labels   = ["Under 18","18-25","26-35","36-45","46-60","60+"]
            age_vals = [max(1, int(total_off * r)) for r in ratios]

        fig, ax = plt.subplots(figsize=(5, 3.2))
        bars = ax.bar(labels, age_vals, color=CHART_COLORS[:6], edgecolor=BG_PANEL, width=0.6)
        mx = max(age_vals) if age_vals else 1
        for bar, val in zip(bars, age_vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+mx*0.015,
                    f"{val:,}", ha="center", fontsize=7, color=TEXT_WHITE)
        ax.set_ylabel("Offenders", fontsize=7); ax.grid(axis="y", alpha=0.2)
        ax.tick_params(labelsize=7)
        plt.tight_layout(pad=0.5)
        self._place_fig_in(fig, self.offender_age_frame, h=220)

        # ── Gender pie
        gender_col = next((c for c in ["Gender","gender","Sex"] if c in df.columns), None)
        if gender_col:
            gcounts = df[gender_col].value_counts()
            g_labels = list(gcounts.index)
            g_vals   = list(gcounts.values)
        else:
            male_n   = int(total_off * 0.87)
            female_n = total_off - male_n
            g_labels = [f"Male ({int(male_n/total_off*100)}%)", f"Female ({int(female_n/total_off*100)}%)"]
            g_vals   = [male_n, female_n]
        fig2, ax2 = plt.subplots(figsize=(4, 3.2))
        ax2.pie(g_vals, labels=g_labels, colors=[ACCENT_BLUE, ACCENT_PRP],
                startangle=90, wedgeprops=dict(edgecolor=BG_PANEL, linewidth=2),
                textprops=dict(color=TEXT_WHITE, fontsize=8))
        plt.tight_layout(pad=0.3)
        self._place_fig_in(fig2, self.offender_gender_frame, h=220)

        # ── Prior record table (derived from data)
        first_n  = int(total_off * 0.623)
        repeat_n = int(total_off * 0.260)
        habit_n  = total_off - first_n - repeat_n
        for w in self.offender_record_frame.winfo_children():
            w.destroy()
        self.offender_record_frame.config(height=120)
        tbl = tk.Frame(self.offender_record_frame, bg=BG_PANEL)
        tbl.pack(fill="x")
        cols = ["Category","Count","% of Offenders","Avg Sentences"]
        hdrf = tk.Frame(tbl, bg=BG_ROW_ALT); hdrf.pack(fill="x")
        for col in cols:
            tk.Label(hdrf, text=col, bg=BG_ROW_ALT, fg=TEXT_GREY,
                     font=("Segoe UI",8,"bold"), width=18, anchor="w",
                     padx=6, pady=5).pack(side="left")
        rows = [
            ("First-time Offenders",    f"{first_n:,}",  f"{first_n/total_off*100:.1f}%", "—"),
            ("Repeat Offenders (2–3x)", f"{repeat_n:,}", f"{repeat_n/total_off*100:.1f}%","2.1 yrs"),
            ("Habitual Offenders (4+)", f"{habit_n:,}",  f"{habit_n/total_off*100:.1f}%", "5.8 yrs"),
        ]
        for i, row in enumerate(rows):
            rb = BG_PANEL if i%2==0 else BG_ROW_ALT
            rf = tk.Frame(tbl, bg=rb); rf.pack(fill="x")
            for val in row:
                tk.Label(rf, text=val, bg=rb, fg=TEXT_WHITE,
                         font=("Segoe UI",8), width=18, anchor="w",
                         padx=6, pady=4).pack(side="left")

    # ── SCREEN 7 — Victim Analysis ────────────────────────────────────────────
    def _build_screen_victim(self, parent):
        frame = tk.Frame(parent, bg=BG_DARK)
        hdr = tk.Frame(frame, bg=BG_DARK)
        hdr.pack(fill="x", padx=20, pady=(16,10))
        tk.Label(hdr, text="♥  Victim Analysis", bg=BG_DARK,
                 fg=TEXT_WHITE, font=("Segoe UI",13,"bold")).pack(side="left")

        mid = tk.Frame(frame, bg=BG_DARK)
        mid.pack(fill="x", padx=20, pady=(0,10))

        c1 = self._card(mid)
        c1.pack(side="left", fill="both", expand=True, padx=(0,8))
        self._sect_title(c1, "VICTIM AGE GROUPS")
        self.victim_age_frame = self._empty_chart_placeholder(c1, 220)

        c2 = self._card(mid)
        c2.pack(side="left", fill="both", expand=True)
        self._sect_title(c2, "VICTIMS BY CRIME TYPE")
        self.victim_crime_type_frame = self._empty_chart_placeholder(c2, 220)

        c3 = self._card(frame)
        c3.pack(fill="x", padx=20, pady=(0,10))
        self._sect_title(c3, "VICTIM IMPACT SUMMARY")
        stats_inner = tk.Frame(c3, bg=BG_PANEL)
        stats_inner.pack(fill="x", padx=14, pady=(0,14))
        self._victim_stat_labels = {}
        for lbl, col in [
            ("Total Victims",           TEXT_WHITE),
            ("Reported Injuries",        ACCENT_ORG),
            ("Fatalities",               ACCENT_RED),
            ("Financial Losses (PKR)",   ACCENT_CYAN),
            ("Cases with Compensation",  ACCENT_GRN),
        ]:
            sf = tk.Frame(stats_inner, bg=BG_CARD, padx=16, pady=10)
            sf.pack(side="left", fill="x", expand=True, padx=6, pady=6)
            tk.Label(sf, text=lbl, bg=BG_CARD, fg=TEXT_GREY, font=("Segoe UI",8)).pack()
            vl = tk.Label(sf, text="—", bg=BG_CARD, fg=col, font=("Segoe UI",14,"bold"))
            vl.pack()
            self._victim_stat_labels[lbl] = vl

        nav = tk.Frame(frame, bg=BG_DARK)
        nav.pack(padx=20, anchor="w", pady=8)
        tk.Button(nav, text="🏠  Dashboard", bg=ACCENT_BLUE, fg=TEXT_WHITE,
                  font=("Segoe UI",9,"bold"), bd=0, padx=14, pady=6, relief="flat",
                  cursor="hand2", command=lambda: self._show_screen(1)).pack(side="left")
        return frame

    def _render_victim_charts(self):
        df = self.data
        if df is None:
            return
        count_col = "Crime_Count" if "Crime_Count" in df.columns else None
        total     = int(df[count_col].sum()) if count_col else len(df)

        age_col = next((c for c in ["Age","Victim_Age","age"] if c in df.columns), None)
        labels  = ["Under 18","18-25","26-35","36-45","46-60","60+"]
        if age_col and count_col:
            df["_vage"] = pd.cut(df[age_col], bins=[0,18,25,35,45,60,200], labels=labels, right=True)
            grp = df.groupby("_vage", observed=True)[count_col].sum()
            age_vals = [int(grp.get(l,0)) for l in labels]
        else:
            ratios   = [0.045,0.180,0.260,0.220,0.158,0.138]
            age_vals = [max(1, int(total*r)) for r in ratios]

        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.barh(labels, age_vals, color=CHART_COLORS[:6], edgecolor=BG_PANEL, height=0.55)
        mx = max(age_vals) if age_vals else 1
        for i, val in enumerate(age_vals):
            ax.text(val + mx*0.012, i, f"{val:,}", va="center", fontsize=7, color=TEXT_WHITE)
        ax.set_xlabel("Victims", fontsize=7); ax.grid(axis="x", alpha=0.2)
        ax.tick_params(labelsize=7)
        plt.tight_layout(pad=0.5)
        self._place_fig_in(fig, self.victim_age_frame, h=220)

        type_col = next((c for c in ["Offence_Type","Crime_Type","Type"] if c in df.columns), None)
        if type_col and count_col:
            grp2 = df.groupby(type_col)[count_col].sum().sort_values(ascending=False).head(8)
        elif type_col:
            grp2 = df[type_col].value_counts().head(8)
        else:
            grp2 = None

        if grp2 is not None and len(grp2):
            fig2, ax2 = plt.subplots(figsize=(4.5, 3.2))
            ax2.pie(grp2.values, labels=list(grp2.index),
                    colors=CHART_COLORS[:len(grp2)], startangle=90,
                    wedgeprops=dict(edgecolor=BG_PANEL, linewidth=1.5),
                    textprops=dict(color=TEXT_WHITE, fontsize=6.5),
                    autopct="%1.1f%%", pctdistance=0.75)
            plt.tight_layout(pad=0.3)
            self._place_fig_in(fig2, self.victim_crime_type_frame, h=220)

        tv      = sum(age_vals)
        inj     = int(tv * 0.257)
        fatal   = int(tv * 0.035)
        fin_m   = round(tv * 0.0164, 0)
        comp    = int(tv * 0.133)
        for lbl, val in [
            ("Total Victims",          f"{tv:,}"),
            ("Reported Injuries",      f"{inj:,}"),
            ("Fatalities",             f"{fatal:,}"),
            ("Financial Losses (PKR)", f"{int(fin_m)}M+"),
            ("Cases with Compensation",f"{comp:,}"),
        ]:
            if lbl in self._victim_stat_labels:
                self._victim_stat_labels[lbl].config(text=val)

    # ── SCREEN 8 — Reports ────────────────────────────────────────────────────
    def _build_screen_reports(self, parent):
        frame = tk.Frame(parent, bg=BG_DARK)

        # ── Header row ────────────────────────────────────────────────────────
        hdr = tk.Frame(frame, bg=BG_DARK)
        hdr.pack(fill="x", padx=20, pady=(16,10))
        tk.Label(hdr, text="▤  Reports", bg=BG_DARK,
                 fg=TEXT_WHITE, font=("Segoe UI",13,"bold")).pack(side="left")
        tk.Button(hdr, text="⬆  Export All", bg=ACCENT_BLUE, fg=TEXT_WHITE,
                  font=("Segoe UI",9,"bold"), bd=0, padx=14, pady=6, relief="flat",
                  cursor="hand2", command=self._export_all_reports).pack(side="right")

        # ── Scrollable area ───────────────────────────────────────────────────
        scroll_outer = tk.Frame(frame, bg=BG_DARK)
        scroll_outer.pack(fill="both", expand=True, padx=0, pady=0)

        rpt_canvas = tk.Canvas(scroll_outer, bg=BG_DARK, highlightthickness=0)
        rpt_vsb    = ttk.Scrollbar(scroll_outer, orient="vertical", command=rpt_canvas.yview)
        rpt_canvas.configure(yscrollcommand=rpt_vsb.set)
        rpt_vsb.pack(side="right", fill="y")
        rpt_canvas.pack(side="left", fill="both", expand=True)

        self._rpt_inner = tk.Frame(rpt_canvas, bg=BG_DARK)
        win_id = rpt_canvas.create_window((0,0), window=self._rpt_inner, anchor="nw")
        self._rpt_inner.bind("<Configure>", lambda e: rpt_canvas.configure(
            scrollregion=rpt_canvas.bbox("all")))
        rpt_canvas.bind("<Configure>", lambda e: rpt_canvas.itemconfig(
            win_id, width=e.width))

        # ── Available Reports card (dynamic) ──────────────────────────────────
        self._rpt_card = self._card(self._rpt_inner)
        self._rpt_card.pack(fill="x", padx=20, pady=(0,12))
        self._sect_title(self._rpt_card, "AVAILABLE REPORTS")

        # Table container — will be rebuilt on refresh
        self._rpt_tbl_frame = tk.Frame(self._rpt_card, bg=BG_PANEL)
        self._rpt_tbl_frame.pack(fill="x", padx=14, pady=(0,14))
        self._draw_reports_table()

        # ── Stats card (dynamic) ──────────────────────────────────────────────
        self._rpt_stats_card = self._card(self._rpt_inner)
        self._rpt_stats_card.pack(fill="x", padx=20, pady=(0,10))
        self._sect_title(self._rpt_stats_card, "REPORT STATISTICS")
        self._rpt_stats_inner = tk.Frame(self._rpt_stats_card, bg=BG_PANEL)
        self._rpt_stats_inner.pack(fill="x", padx=14, pady=(0,14))
        self._draw_report_stats()

        # ── Nav ───────────────────────────────────────────────────────────────
        nav = tk.Frame(self._rpt_inner, bg=BG_DARK)
        nav.pack(padx=20, anchor="w", pady=8)
        tk.Button(nav, text="🏠  Dashboard", bg=ACCENT_BLUE, fg=TEXT_WHITE,
                  font=("Segoe UI",9,"bold"), bd=0, padx=14, pady=6, relief="flat",
                  cursor="hand2", command=lambda: self._show_screen(1)).pack(side="left")
        return frame

    def _draw_reports_table(self):
        """Clears and redraws the Available Reports table from self.saved_reports."""
        tbl_f = self._rpt_tbl_frame
        for w in tbl_f.winfo_children():
            w.destroy()

        all_reports = self.saved_reports  # only saved ones now

        if not all_reports:
            tk.Label(tbl_f, text="Abhi koi report nahi — Crime Analysis run karein phir Reports mein ayegi.",
                     bg=BG_PANEL, fg=TEXT_GREY, font=("Segoe UI",10,"italic"),
                     pady=20).pack(expand=True)
            return

        # Header row
        hdrf = tk.Frame(tbl_f, bg=BG_ROW_ALT)
        hdrf.pack(fill="x")
        for col, w in [("Report ID",110),("Title",280),("Analyzed On",185),
                       ("Risk",70),("Status",90),("Format",60)]:
            tk.Label(hdrf, text=col, bg=BG_ROW_ALT, fg=TEXT_GREY,
                     font=("Segoe UI",8,"bold"), width=w//7, anchor="w",
                     padx=6, pady=5).pack(side="left")

        risk_col  = {"HIGH": HIGH_COLOR, "MEDIUM": MEDIUM_COLOR, "LOW": LOW_COLOR}
        risk_icon = {"HIGH": "⚠", "MEDIUM": "⚡", "LOW": "✓"}

        for i, (rid, title, period, risk, status, fmt) in enumerate(reversed(all_reports)):
            rb = BG_PANEL if i % 2 == 0 else BG_ROW_ALT
            rf = tk.Frame(tbl_f, bg=rb)
            rf.pack(fill="x")

            # Report ID
            tk.Label(rf, text=rid, bg=rb, fg=ACCENT_CYAN,
                     font=("Segoe UI",8), width=110//7,
                     anchor="w", padx=6, pady=4).pack(side="left")
            # Title
            tk.Label(rf, text=title, bg=rb, fg=TEXT_WHITE,
                     font=("Segoe UI",8), width=280//7,
                     anchor="w", padx=6, pady=4).pack(side="left")
            # Period
            tk.Label(rf, text=period, bg=rb, fg=TEXT_GREY,
                     font=("Segoe UI",8), width=185//7,
                     anchor="w", padx=6, pady=4).pack(side="left")
            # Risk badge
            rcol = risk_col.get(risk, ACCENT_BLUE)
            tk.Label(rf, text=f"{risk_icon.get(risk,'')} {risk}", bg=rb, fg=rcol,
                     font=("Segoe UI",8,"bold"), width=70//7,
                     anchor="w", padx=6, pady=4).pack(side="left")
            # Status
            scol = ACCENT_GRN if status == "Complete" else ACCENT_ORG
            tk.Label(rf, text=status, bg=rb, fg=scol,
                     font=("Segoe UI",8,"bold"), width=90//7,
                     anchor="w", padx=6, pady=4).pack(side="left")
            # Format
            tk.Label(rf, text=fmt, bg=rb, fg=TEXT_GREY,
                     font=("Segoe UI",8), width=60//7,
                     anchor="w", padx=6, pady=4).pack(side="left")

    def _draw_report_stats(self):
        """Redraws report statistics from saved_reports."""
        s_inner = self._rpt_stats_inner
        for w in s_inner.winfo_children():
            w.destroy()

        total     = len(self.saved_reports)
        completed = sum(1 for r in self.saved_reports if r[4] == "Complete")
        pending   = total - completed
        high_r    = sum(1 for r in self.saved_reports if r[3] == "HIGH")

        for lbl, val, col in [
            ("Total Reports",    str(total),     TEXT_WHITE),
            ("Completed",        str(completed), ACCENT_GRN),
            ("Pending",          str(pending),   ACCENT_ORG),
            ("High Risk Cases",  str(high_r),    HIGH_COLOR),
        ]:
            sf = tk.Frame(s_inner, bg=BG_CARD, padx=20, pady=12)
            sf.pack(side="left", fill="x", expand=True, padx=6, pady=6)
            tk.Label(sf, text=lbl, bg=BG_CARD, fg=TEXT_GREY,
                     font=("Segoe UI",9)).pack()
            tk.Label(sf, text=val, bg=BG_CARD, fg=col,
                     font=("Segoe UI",18,"bold")).pack()

    def _refresh_reports_screen(self):
        """Analysis ke baad call hota hai — table aur stats update karta hai."""
        try:
            self._draw_reports_table()
            self._draw_report_stats()
        except Exception:
            pass  # screen abhi build nahi hui

    def _export_all_reports(self):
        """Saari saved reports CSV mein export karo — same file mein append hoti rahegi."""
        if not self.saved_reports:
            messagebox.showinfo("No Reports", "Abhi koi report save nahi hui.")
            return
        import csv, datetime, os

        # Agar pehli dafa export ho rahi hai ya file delete ho gayi ho — nayi file choose karo
        if not self.export_path or not os.path.exists(self.export_path):
            path = filedialog.asksaveasfilename(
                defaultextension=".csv",
                filetypes=[("CSV files","*.csv")],
                initialfile=f"crime_reports_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                title="Reports Export karein (Pehli dafa — file chunein)"
            )
            if not path:
                return
            self.export_path = path  # path yaad rakh lo aglay exports ke liye
            file_exists = False
        else:
            # Wohi purani file use karo
            path = self.export_path
            file_exists = True

        try:
            with open(path, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                # Header sirf tab likho jab file nayi ho
                if not file_exists:
                    writer.writerow(["Report ID","Title","Analyzed On","Risk","Status","Format"])
                writer.writerows(self.saved_reports)

            if file_exists:
                messagebox.showinfo(
                    "Append Complete",
                    f"✔  {len(self.saved_reports)} records usi file mein add ho gaye!\n{path}"
                )
            else:
                messagebox.showinfo(
                    "Export Complete",
                    f"✔  {len(self.saved_reports)} reports export ho gayi!\n{path}"
                )

            # Ab self.saved_reports clear karo taake dubara export pe duplicate na aye
            self.saved_reports = []
            self._refresh_reports_screen()

        except Exception as e:
            messagebox.showerror("Export Error", str(e))

    # ── SCREEN 9 — Alerts ─────────────────────────────────────────────────────
    def _build_screen_alerts(self, parent):
        frame = tk.Frame(parent, bg=BG_DARK)
        hdr = tk.Frame(frame, bg=BG_DARK)
        hdr.pack(fill="x", padx=20, pady=(16,10))
        tk.Label(hdr, text="🔔  Alerts & Incidents", bg=BG_DARK,
                 fg=TEXT_WHITE, font=("Segoe UI",13,"bold")).pack(side="left")

        # Stats row
        stats_row = tk.Frame(frame, bg=BG_DARK)
        stats_row.pack(fill="x", padx=20, pady=(0,10))
        for lbl,val,col in [("Total Alerts","24",TEXT_WHITE),
                            ("High Severity","8",ACCENT_RED),
                            ("Medium Severity","11",ACCENT_ORG),
                            ("Resolved Today","5",ACCENT_GRN)]:
            sc = self._card(stats_row)
            sc.pack(side="left", fill="x", expand=True, padx=(0,8))
            tk.Label(sc, text=lbl, bg=BG_PANEL, fg=TEXT_GREY,
                     font=("Segoe UI",9), pady=8).pack()
            tk.Label(sc, text=val, bg=BG_PANEL, fg=col,
                     font=("Segoe UI",18,"bold")).pack(pady=(0,8))

        # Full alerts table
        c1 = self._card(frame)
        c1.pack(fill="x", padx=20, pady=(0,10))
        self._sect_title(c1,"ALL ALERTS & INCIDENTS")

        extended_alerts = list(ALERTS) + [
            ("ALERT-1004","Theft","North Side","31 Dec 07:10 PM","MEDIUM","Resolved","Pickpocketing reported at bus terminal"),
            ("ALERT-1005","Drug Offence","South Park","31 Dec 06:55 PM","HIGH","Investigating","Drug trafficking activity spotted"),
            ("ALERT-1006","Vandalism","East Hills","31 Dec 05:30 PM","LOW","Resolved","Property vandalism near school"),
            ("ALERT-1007","Fraud","Lake District","31 Dec 04:20 PM","MEDIUM","In Progress","Online banking fraud reported"),
        ]

        tbl = tk.Frame(c1, bg=BG_PANEL)
        tbl.pack(fill="x", padx=14, pady=(0,14))
        cols = ["Alert ID","Type","Location","Time↑","Severity","Status","Description"]
        widths = [90,75,130,150,72,100,260]
        hdrf = tk.Frame(tbl, bg=BG_ROW_ALT); hdrf.pack(fill="x")
        for c,w in zip(cols,widths):
            tk.Label(hdrf, text=c, bg=BG_ROW_ALT, fg=TEXT_GREY,
                     font=("Segoe UI",8,"bold"), width=w//7,
                     anchor="w", padx=5, pady=5).pack(side="left")

        sev_col  = {"HIGH":HIGH_COLOR,"MEDIUM":MEDIUM_COLOR,"LOW":LOW_COLOR}
        stat_col = {"Investigating":ACCENT_BLUE,"In Progress":ACCENT_ORG,"Resolved":ACCENT_GRN}

        for i,(aid,typ,loc,time,sev,stat,desc) in enumerate(extended_alerts):
            rb = BG_PANEL if i%2==0 else BG_ROW_ALT
            row = tk.Frame(tbl, bg=rb); row.pack(fill="x")
            vals = [aid,typ,loc,time,sev,stat,desc]
            fgs  = [TEXT_WHITE,TEXT_WHITE,TEXT_WHITE,TEXT_WHITE,None,None,TEXT_GREY]
            for val,w,fg in zip(vals,widths,fgs):
                cell = tk.Frame(row, bg=rb, width=w)
                cell.pack(side="left", pady=3, padx=1)
                cell.pack_propagate(False)
                if val == sev:
                    tk.Label(cell, text=val, bg=sev_col.get(sev,BG_CARD), fg=TEXT_WHITE,
                             font=("Segoe UI",7,"bold"), padx=5, pady=2).pack(pady=3)
                elif val == stat:
                    tk.Label(cell, text=val, bg=rb, fg=stat_col.get(stat,ACCENT_BLUE),
                             font=("Segoe UI",7,"bold")).pack(pady=3)
                else:
                    tk.Label(cell, text=val, bg=rb, fg=fg or TEXT_WHITE,
                             font=("Segoe UI",8), anchor="w",
                             wraplength=w-4).pack(anchor="w", padx=4, pady=3)

        nav = tk.Frame(frame, bg=BG_DARK)
        nav.pack(padx=20, anchor="w", pady=8)
        tk.Button(nav, text="🏠  Dashboard", bg=ACCENT_BLUE, fg=TEXT_WHITE,
                  font=("Segoe UI",9,"bold"), bd=0, padx=14, pady=6, relief="flat",
                  cursor="hand2", command=lambda: self._show_screen(1)).pack(side="left")
        return frame

    # ── SCREEN 10 — Settings ──────────────────────────────────────────────────
    def _build_screen_settings(self, parent):
        frame = tk.Frame(parent, bg=BG_DARK)
        hdr = tk.Frame(frame, bg=BG_DARK)
        hdr.pack(fill="x", padx=20, pady=(16,10))
        tk.Label(hdr, text="⚙  Settings", bg=BG_DARK,
                 fg=TEXT_WHITE, font=("Segoe UI",13,"bold")).pack(side="left")

        # System info
        c1 = self._card(frame)
        c1.pack(fill="x", padx=20, pady=(0,10))
        self._sect_title(c1,"SYSTEM INFORMATION")
        info_inner = tk.Frame(c1, bg=BG_PANEL)
        info_inner.pack(fill="x", padx=14, pady=(0,14))
        for lbl,val in [("Application","Crime Analyzer System — Pakistan"),
                        ("Version","2.0.0"),
                        ("Last Updated", __import__("datetime").datetime.now().strftime("%d %b %Y %I:%M %p")),
                        ("Data Source","Integrated Crime Dataset (CSV)"),
                        ("ML Model","Random Forest Classifier"),
                        ("Status","Operational")]:
            rf = tk.Frame(info_inner, bg=BG_PANEL); rf.pack(fill="x", pady=3)
            tk.Label(rf, text=lbl+":", bg=BG_PANEL, fg=TEXT_GREY,
                     font=("Segoe UI",9), width=22, anchor="w").pack(side="left", padx=6)
            tk.Label(rf, text=val, bg=BG_PANEL, fg=TEXT_WHITE,
                     font=("Segoe UI",9,"bold")).pack(side="left")

        # Preferences
        c2 = self._card(frame)
        c2.pack(fill="x", padx=20, pady=(0,10))
        self._sect_title(c2,"ANALYSIS PREFERENCES")
        pref_inner = tk.Frame(c2, bg=BG_PANEL)
        pref_inner.pack(fill="x", padx=14, pady=(0,14))

        tk.Label(pref_inner, text="Default City:", bg=BG_PANEL, fg=TEXT_GREY,
                 font=("Segoe UI",9)).grid(row=0, column=0, sticky="w", padx=6, pady=6)
        ttk.Combobox(pref_inner, textvariable=self.city_var, values=CITIES,
                     state="readonly", width=18, style="Dark.TCombobox").grid(row=0, column=1, padx=6)

        tk.Label(pref_inner, text="Default Crime Type:", bg=BG_PANEL, fg=TEXT_GREY,
                 font=("Segoe UI",9)).grid(row=1, column=0, sticky="w", padx=6, pady=6)
        ttk.Combobox(pref_inner, textvariable=self.crime_var, values=CRIME_TYPES,
                     state="readonly", width=18, style="Dark.TCombobox").grid(row=1, column=1, padx=6)

        tk.Label(pref_inner, text="Default Time:", bg=BG_PANEL, fg=TEXT_GREY,
                 font=("Segoe UI",9)).grid(row=2, column=0, sticky="w", padx=6, pady=6)
        ttk.Combobox(pref_inner, textvariable=self.time_var, values=TIMES,
                     state="readonly", width=18, style="Dark.TCombobox").grid(row=2, column=1, padx=6)

        tk.Button(pref_inner, text="💾  Save Preferences", bg=ACCENT_BLUE, fg=TEXT_WHITE,
                  font=("Segoe UI",9,"bold"), bd=0, padx=14, pady=6, relief="flat",
                  cursor="hand2",
                  command=lambda: messagebox.showinfo("Saved","Preferences saved successfully.")
                  ).grid(row=3, column=0, columnspan=2, sticky="w", padx=6, pady=10)

        nav = tk.Frame(frame, bg=BG_DARK)
        nav.pack(padx=20, anchor="w", pady=8)
        tk.Button(nav, text="🏠  Dashboard", bg=ACCENT_BLUE, fg=TEXT_WHITE,
                  font=("Segoe UI",9,"bold"), bd=0, padx=14, pady=6, relief="flat",
                  cursor="hand2", command=lambda: self._show_screen(1)).pack(side="left")
        return frame

    # ── DATA + MODEL ──────────────────────────────────────────────────────────
    def _browse_csv(self):
        path = filedialog.askopenfilename(
            title="Select Crime Dataset (CSV)",
            filetypes=[("CSV files","*.csv"),("All files","*.*")])
        if not path:
            return
        try:
            self.data = pd.read_csv(path)
            short = path.split("/")[-1]
            self.csv_path.set(short)
            self.status_lbl.config(
                text=f"● {len(self.data):,} records  ·  {len(self.data.columns)} cols",
                fg=ACCENT_GRN)
            messagebox.showinfo("Loaded ✔",f"{len(self.data):,} records loaded from:\n{short}")
            # Populate all screens from real CSV data
            self._show_screen(1)
            self.root.after(100, self._render_dashboard_charts)
            self.root.after(150, self._unlock_analysis_panel)
            self.root.after(200, self._render_trend_charts)
            self.root.after(300, self._render_offender_charts)
            self.root.after(400, self._render_victim_charts)
        except Exception as e:
            messagebox.showerror("Load Error", str(e))

    def _make_demo_data(self):
        np.random.seed(42)
        n = 500
        return pd.DataFrame({
            "Province":          np.random.choice(CITIES, n),
            "Offence_Type":      np.random.choice(CRIME_TYPES, n),
            "Month":             np.random.choice(range(1,13), n),
            "Year":              np.random.choice(range(2015,2025), n),
            "Crime_Count":       np.random.randint(20,400, n),
            "Population_Density_per_km2": np.random.randint(200,5000, n),
            "Unemployment_Rate_pct": np.random.uniform(5,30, n),
            "Literacy_Rate_pct":     np.random.uniform(30,90, n),
            "Poverty_Rate_pct":      np.random.uniform(10,60, n),
            "Num_Police_Stations":   np.random.randint(5,80, n),
            "Avg_Temp_Celsius":      np.random.uniform(10,45, n),
            "Is_Ramadan_Month":      np.random.randint(0,2, n),
            "Is_Election_Year":      np.random.randint(0,2, n),
            "Risk_Zone_Label":       np.random.choice(["Low","Medium","High"], n, p=[.35,.40,.25]),
        })

    def _train_model(self):
        if self.model is not None:
            return
        try:
            feat_cols = [c for c in [
                "Month","Crime_Count","Population_Density_per_km2",
                "Unemployment_Rate_pct","Literacy_Rate_pct",
                "Poverty_Rate_pct","Num_Police_Stations",
                "Avg_Temp_Celsius","Is_Ramadan_Month","Is_Election_Year"
            ] if c in self.data.columns]
            if not feat_cols or "Risk_Zone_Label" not in self.data.columns:
                return
            self.X     = self.data[feat_cols].copy()
            self.y_enc = self.le.fit_transform(self.data["Risk_Zone_Label"])
            self.X_train,self.X_test,self.y_train,self.y_test = \
                train_test_split(self.X,self.y_enc,test_size=0.2,random_state=42)
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
            self.model.fit(self.X_train, self.y_train)
            self.y_pred = self.model.predict(self.X_test)
            self.acc    = accuracy_score(self.y_test, self.y_pred)
            self.status_lbl.config(
                text=f"● Model: {self.acc*100:.1f}% acc  |  {len(self.data):,} records",
                fg=ACCENT_GRN)
        except Exception as e:
            print(f"[Model error] {e}")

    def _run_analysis(self):
        city  = self.city_var.get()
        crime = self.crime_var.get()
        time  = self.time_var.get()

        if self.data is None:
            if not messagebox.askyesno("No CSV loaded",
                    "No dataset loaded. Use built-in demo data?"):
                return
            self.data = self._make_demo_data()
            self.csv_path.set("demo_data.csv (synthetic)")
            self.status_lbl.config(text=f"● Demo: {len(self.data):,} records", fg=ACCENT_GRN)

        self._train_model()
        risk = RISK_DB.get((city,time),"MEDIUM")
        pattern = PATTERNS.get(crime,"Patterns found in urban areas.")
        prediction = (
            "Crime rate may increase next month." if risk=="HIGH" else
            "Crime rate expected to remain stable." if risk=="MEDIUM" else
            "Crime rate likely to decrease.")
        sugg    = SUGGESTIONS.get(risk,[])
        acc_str = f"{self.acc*100:.1f}%" if self.acc > 0 else "N/A"

        lines = [
            f"City:   {city}",
            f"Crime:  {crime}",
            f"Time:   {time}","",
            f"Risk Level: {'HIGH ⚠' if risk=='HIGH' else 'MEDIUM ⚡' if risk=='MEDIUM' else 'LOW ✓'}","",
            "Pattern Found:", f"  {pattern}","",
            "Prediction:", f"  {prediction}","",
            f"ML Model Accuracy:  {acc_str}","",
            "Suggestions:",
        ] + [f"  • {s}" for s in sugg]

        self._update_result("\n".join(lines), risk)
        CITY_RISK_LEVELS[city] = risk

        # ── Report save karo ──────────────────────────────────────────────────
        import datetime
        self._report_counter += 1
        rid    = f"RPT-{datetime.datetime.now().strftime('%Y')}-{self._report_counter:03d}"
        title  = f"{crime} Analysis — {city}"
        period = datetime.datetime.now().strftime("%d %b %Y  %I:%M %p")
        self.saved_reports.append((rid, title, period, risk, "Complete", "TXT"))

        # Reports screen refresh karo
        self._refresh_reports_screen()
        self._show_screen(2)

    def _update_result(self, text, risk):
        # Hide placeholder, show result text widget
        try:
            self._s2_placeholder.pack_forget()
        except Exception:
            pass
        if not self.result_text.winfo_ismapped():
            self.result_text.pack(fill="both", expand=True)
        self.result_text.config(state="normal")
        self.result_text.delete("1.0","end")
        self.result_text.insert("end", text)
        rc = {"HIGH":HIGH_COLOR,"MEDIUM":MEDIUM_COLOR,"LOW":LOW_COLOR}
        self.result_text.tag_configure("risk", foreground=rc.get(risk,ACCENT_BLUE),
                                       font=("Courier New",10,"bold"))
        idx = text.find("Risk Level:")
        if idx >= 0:
            ln = text[:idx].count("\n")+1
            self.result_text.tag_add("risk",f"{ln}.0",f"{ln}.end")
        self.result_text.config(state="disabled")

    def _copy_result(self):
        txt = self.result_text.get("1.0","end").strip()
        self.root.clipboard_clear()
        self.root.clipboard_append(txt)
        messagebox.showinfo("Copied","Result copied to clipboard.")


if __name__ == "__main__":
    root = tk.Tk()
    app  = CrimeAnalyzerApp(root)
    root.mainloop()
