# -*- coding: utf-8 -*-
import math
import tkinter as tk
from tkinter import filedialog
import customtkinter as ctk
from PIL import Image
import json

# Configuration
ctk.set_appearance_mode("dark")

# Palette
BG_BASE = "#070a09"
GRID_BASE = "#0f1f18"
ACCENT_GREEN = "#10b981"
CARD_BG = "#111827" 
CARD_BORDER = "#1e293b" 
TEXT_WHITE = "#e1e3e1"
TEXT_SUBTEXT = "#bbcabf"
TEXT_DARK = "#070a09"

FONTS = ("Inter", "Segoe UI", "Helvetica Neue")

def rgb_to_hex(r, g, b):
    return f"#{int(r):02x}{int(g):02x}{int(b):02x}"

def interpolate_color(c1, c2, factor):
    r1, g1, b1 = int(c1[1:3], 16), int(c1[3:5], 16), int(c1[5:7], 16)
    r2, g2, b2 = int(c2[1:3], 16), int(c2[3:5], 16), int(c2[5:7], 16)
    r = r1 + (r2 - r1) * factor
    g = g1 + (g2 - g1) * factor
    b = b1 + (b2 - b1) * factor
    return rgb_to_hex(r, g, b)

class AnimatedGrid(tk.Canvas):
    def __init__(self, parent, **kwargs):
        super().__init__(parent, bg=BG_BASE, highlightthickness=0, **kwargs)
        self.time_step = 0
        self.grid_spacing = 32
        self.bind("<Configure>", self.on_resize)
        self.width = 1280
        self.height = 720
        self.after(50, self._draw_static_grid)
        self.after(20, self._animate)

    def on_resize(self, event):
        self.width = event.width
        self.height = event.height
        self._draw_static_grid()

    def _draw_static_grid(self):
        self.delete("static_grid")
        for x in range(0, self.width, self.grid_spacing):
            self.create_line(x, 0, x, self.height, fill=GRID_BASE, tags="static_grid")
        for y in range(0, self.height, self.grid_spacing):
            self.create_line(0, y, self.width, y, fill=GRID_BASE, tags="static_grid")

    def _animate(self):
        self.delete("wave_line")
        speed = 25
        band_width = 300
        wave_position = (self.time_step * speed) % (self.width + self.height + band_width*2) - band_width
        
        for y in range(0, self.height, self.grid_spacing):
            for x in range(0, self.width, self.grid_spacing):
                dist = abs((x + y) - wave_position)
                if dist < band_width:
                    intensity = 1.0 - (dist / band_width)
                    intensity = intensity ** 2
                    color = interpolate_color(GRID_BASE, ACCENT_GREEN, intensity)
                    if x + self.grid_spacing <= self.width:
                        self.create_line(x, y, x + self.grid_spacing, y, fill=color, tags="wave_line", width=2)
                    if y + self.grid_spacing <= self.height:
                        self.create_line(x, y, x, y + self.grid_spacing, fill=color, tags="wave_line", width=2)

        self.time_step += 1
        self.after(20, self._animate)

class CircuitVisionApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Circuit Vision")
        self.geometry("1280x720")
        self.configure(fg_color=BG_BASE)

        # 1. Animated Scanner Grid Background
        self.bg_canvas = AnimatedGrid(self)
        self.bg_canvas.place(x=0, y=0, relwidth=1, relheight=1)

        # 2. Header (Persistent)
        self.header_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.header_frame.place(x=40, y=40)
        
        self.brand_label = ctk.CTkLabel(
            self.header_frame, 
            text="⚙️ Circuit Vision", 
            text_color=TEXT_WHITE, 
            font=ctk.CTkFont(family=FONTS[0], size=20, weight="bold")
        )
        self.brand_label.pack(side="left")

        # 3. Main Centered Wrapper
        self.main_container = ctk.CTkFrame(self, fg_color="transparent")
        self.main_container.place(relx=0.5, rely=0.5, anchor="center")

        self._init_ui_elements()
        self.show_state_1()

    def _init_ui_elements(self):
        # --- State 1 Elements ---
        self.upload_card = ctk.CTkFrame(
            self.main_container, 
            fg_color=CARD_BG, 
            border_color=CARD_BORDER,
            border_width=1,
            corner_radius=20,
            width=500,
            height=300
        )
        self.upload_card.pack_propagate(False)
        
        self.upload_btn = ctk.CTkButton(
            self.upload_card,
            text="  [ Upload Hand-Drawn Sketch ]  ", 
            fg_color=ACCENT_GREEN, 
            hover_color="#0e996d",
            text_color=TEXT_DARK, 
            font=ctk.CTkFont(family=FONTS[0], size=14, weight="bold"),
            corner_radius=20,
            height=50,
            command=self.handle_upload
        )

        # --- State 2 Elements ---
        self.status_badge = ctk.CTkFrame(
            self.main_container, 
            fg_color="#072a1e", 
            border_color=ACCENT_GREEN, 
            border_width=1, 
            corner_radius=20
        )
        self.status_label = ctk.CTkLabel(
            self.status_badge, 
            text="● Circuit Valid & Verified", 
            text_color=ACCENT_GREEN, 
            font=ctk.CTkFont(family=FONTS[0], size=12, weight="bold")
        )
        self.status_label.pack(padx=24, pady=8)

        # Two-Column Container for Sketch + Netlist
        self.two_col_frame = ctk.CTkFrame(self.main_container, fg_color="transparent")

        # Left Card: Sketch Preview
        self.sketch_card = ctk.CTkFrame(
            self.two_col_frame, 
            fg_color=CARD_BG, 
            border_color=CARD_BORDER,
            border_width=1,
            corner_radius=18,
            width=450,
            height=400
        )
        self.sketch_card.pack_propagate(False)

        self.sketch_title = ctk.CTkLabel(
            self.sketch_card, 
            text="Uploaded Sketch", 
            text_color=TEXT_WHITE, 
            font=ctk.CTkFont(family=FONTS[0], size=16, weight="bold")
        )
        self.img_label = ctk.CTkLabel(self.sketch_card, text="")

        # Right Card: Netlist Data
        self.netlist_card = ctk.CTkFrame(
            self.two_col_frame, 
            fg_color=CARD_BG, 
            border_color=CARD_BORDER,
            border_width=1,
            corner_radius=18,
            width=450,
            height=400
        )
        self.netlist_card.pack_propagate(False)

        self.netlist_title = ctk.CTkLabel(
            self.netlist_card, 
            text="< > Netlist Data", 
            text_color=TEXT_WHITE, 
            font=ctk.CTkFont(family=FONTS[0], size=16, weight="bold")
        )
        
        self.netlist_textbox = ctk.CTkTextbox(
            self.netlist_card,
            font=ctk.CTkFont(family="Consolas", size=12),
            fg_color="#070a09",
            text_color=ACCENT_GREEN,
            corner_radius=12,
            border_width=1,
            border_color=CARD_BORDER,
            wrap="word",
        )
        self.netlist_textbox.configure(state="disabled")

        # Action Center Card
        self.action_card = ctk.CTkFrame(
            self.main_container, 
            fg_color=CARD_BG, 
            border_color=CARD_BORDER,
            border_width=1,
            corner_radius=20
        )
        self.action_title = ctk.CTkLabel(
            self.action_card, 
            text="Circuit verified with zero errors.", 
            text_color=TEXT_WHITE, 
            font=ctk.CTkFont(family=FONTS[0], size=20, weight="bold")
        )
        self.action_subtext = ctk.CTkLabel(
            self.action_card, 
            text="Would you like to launch this model in MATLAB?", 
            text_color=TEXT_SUBTEXT, 
            font=ctk.CTkFont(family=FONTS[0], size=14)
        )
        
        self.buttons_frame = ctk.CTkFrame(self.action_card, fg_color="transparent")
        
        self.btn_export = ctk.CTkButton(
            self.buttons_frame, 
            text="  [ Export & Open MATLAB Model (.slx) ]  ", 
            fg_color=ACCENT_GREEN, 
            hover_color="#0e996d",
            text_color=TEXT_DARK, 
            font=ctk.CTkFont(family=FONTS[0], size=14, weight="bold"),
            corner_radius=20,
            height=45
        )
        self.btn_scan = ctk.CTkButton(
            self.buttons_frame, 
            text="  [ Scan Another Sketch ]  ", 
            fg_color="transparent", 
            border_color=ACCENT_GREEN, 
            border_width=1, 
            hover_color="#072a1e",
            text_color=ACCENT_GREEN, 
            font=ctk.CTkFont(family=FONTS[0], size=14, weight="bold"),
            corner_radius=20,
            height=45,
            command=self.show_state_1
        )

    def update_netlist_display(self, json_string):
        self.netlist_textbox.configure(state="normal")
        self.netlist_textbox.delete("0.0", "end")
        self.netlist_textbox.insert("0.0", json_string)
        self.netlist_textbox.configure(state="disabled")

    def _forget_all(self):
        self.upload_card.pack_forget()
        self.status_badge.pack_forget()
        self.two_col_frame.pack_forget()
        self.sketch_card.pack_forget()
        self.netlist_card.pack_forget()
        self.action_card.pack_forget()

    def show_state_1(self):
        self._forget_all()
        self.upload_card.pack(pady=(0, 0), anchor="center")
        self.upload_btn.place(relx=0.5, rely=0.5, anchor="center")

    def show_state_2(self, filepath):
        self._forget_all()

        try:
            img = Image.open(filepath)
            img.thumbnail((400, 300), Image.LANCZOS)
            self.ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
            self.img_label.configure(image=self.ctk_img)
        except Exception:
            fallback = Image.new("RGB", (400, 300), color="#1e293b")
            self.ctk_img = ctk.CTkImage(light_image=fallback, dark_image=fallback, size=(400, 300))
            self.img_label.configure(image=self.ctk_img)

        # Repack State 2 Elements
        self.status_badge.pack(pady=(0, 20))
        
        self.two_col_frame.pack(pady=(0, 20), fill="x")
        
        self.sketch_card.pack(side="left", padx=(0, 10))
        self.sketch_title.pack(anchor="w", padx=20, pady=(20, 15))
        self.img_label.pack(padx=20, pady=(0, 20), anchor="center")
        
        self.netlist_card.pack(side="right", padx=(10, 0))
        self.netlist_title.pack(anchor="w", padx=20, pady=(20, 15))
        self.netlist_textbox.pack(fill="both", expand=True, padx=20, pady=(0, 20))

        self.action_card.pack(fill="x")
        self.action_title.pack(pady=(25, 5))
        self.action_subtext.pack(pady=(0, 20))
        
        self.buttons_frame.pack(pady=(0, 25))
        self.btn_export.pack(side="left", padx=(0, 16))
        self.btn_scan.pack(side="left")

        # Mock JSON data
        mock_data = {
            "components": [
                {"id": "R1", "type": "resistor", "value": "10k"},
                {"id": "C1", "type": "capacitor", "value": "100nF"}
            ],
            "status": "valid"
        }
        self.update_netlist_display(json.dumps(mock_data, indent=4))

    def handle_upload(self):
        filepath = filedialog.askopenfilename(
            title="Select a circuit sketch",
            filetypes=[("Image files", "*.png *.jpg *.jpeg")]
        )
        if filepath:
            self.show_state_2(filepath)

if __name__ == "__main__":
    app = CircuitVisionApp()
    app.mainloop()
