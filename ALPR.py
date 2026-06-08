import subprocess
import cv2
import numpy as np
import threading
import time
import re
import base64
import requests
import pytesseract
import difflib
import lgpio  
from flask import Flask, render_template, Response, jsonify


PIN_SERWA = 18  
szlaban_otwarty = False
szlaban_dostepny = False

try:
    try:
        chip = lgpio.gpiochip_open(0)
    except:
        chip = lgpio.gpiochip_open(4)
        
    lgpio.gpio_claim_output(chip, PIN_SERWA)
    szlaban_dostepny = True
    
    lgpio.tx_servo(chip, PIN_SERWA, 2000)
    time.sleep(1) 
    
    lgpio.tx_servo(chip, PIN_SERWA, 0)
    time.sleep(0.05)
    lgpio.gpio_write(chip, PIN_SERWA, 0)
    
    print("✅ Serwomechanizm zainicjowany. Szlaban opuszczony, napięcie odcięte (0V).")
except Exception as e:
    print(f"⚠️ Błąd inicjalizacji sprzętu GPIO: {e}")

def otworz_szlaban():
    global szlaban_otwarty
    if not szlaban_dostepny or szlaban_otwarty:
        return

    try:
        szlaban_otwarty = True
        print("🚧 MECHANIZM: Podnoszę szlaban (Sygnał 1000 us)...")
        lgpio.tx_servo(chip, PIN_SERWA, 1000) 
        
        time.sleep(1) 
        
        lgpio.tx_servo(chip, PIN_SERWA, 0)
        time.sleep(0.05)
        lgpio.gpio_write(chip, PIN_SERWA, 0)
        
        time.sleep(9) 
        
        print("🚧 MECHANIZM: Opuszczam szlaban (Sygnał 2000 us)...")
        lgpio.tx_servo(chip, PIN_SERWA, 2000) 
        time.sleep(1)
        
    except Exception as e:
        print(f"⚠️ Awaria mechanizmu szlabanu: {e}")
    finally:
       
        lgpio.tx_servo(chip, PIN_SERWA, 0)
        time.sleep(0.05)
        lgpio.gpio_write(chip, PIN_SERWA, 0) 
        szlaban_otwarty = False

API_KEY = "BfY6ITyCa1eXjB98tjcG"
API_URL = f"https://detect.roboflow.com/vehicle-registration-plates-trudk/2?api_key={API_KEY}"

app = Flask(__name__)

POSZUKIWANE_TABLICE = {"XYZ43210", "W1TEST", "PO54321", "K1KRAK"}

najnowsza_klatka = None
ostatnie_wyniki_ai = None

status_dla_strony = {"wiadomosc": "Czekam na pojazd...", "typ": "info", "procent": ""}
historia_pojazdow = [] 
ostatni_zapis = {"tablica": "", "czas": 0} 

dane_na_wideo = {"tekst": "Skanowanie...", "kolor": (0, 255, 255)}

def kamerzysta():
    global najnowsza_klatka
    komenda = [
        "rpicam-vid", "-t", "0", "--codec", "mjpeg", 
        "--width", "640", "--height", "480", "--framerate", "10",
        "--inline", "--nopreview", "-o", "-"           
    ]
    proces = subprocess.Popen(komenda, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    bufor = b''
    while True:
        dane = proces.stdout.read(8192)
        if not dane: break
        bufor += dane
        ostatni_koniec = bufor.rfind(b'\xff\xd9')
        if ostatni_koniec != -1:
            ostatni_poczatek = bufor.rfind(b'\xff\xd8', 0, ostatni_koniec)
            if ostatni_poczatek != -1:
                klatka_bajty = bufor[ostatni_poczatek:ostatni_koniec+2]
                bufor = bufor[ostatni_koniec+2:]
                nparr = np.frombuffer(klatka_bajty, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if img is not None:
                    najnowsza_klatka = img

threading.Thread(target=kamerzysta, daemon=True).start()

def pracownik_ai():
    global ostatnie_wyniki_ai, status_dla_strony, historia_pojazdow, ostatni_zapis, dane_na_wideo
    while True:
        if najnowsza_klatka is not None:
            klatka_do_analizy = najnowsza_klatka.copy()
            
            try:
                _, buffer = cv2.imencode('.jpg', klatka_do_analizy, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                img_str = base64.b64encode(buffer).decode("ascii")
                
                resp = requests.post(API_URL, data=img_str, headers={"Content-Type": "application/x-www-form-urlencoded"}, timeout=5)
                
                if resp.status_code == 200:
                    wynik = resp.json()
                    ostatnie_wyniki_ai = wynik.get('predictions', [])
                    
                    if not ostatnie_wyniki_ai:
                         dane_na_wideo = {"tekst": "Skanowanie...", "kolor": (0, 255, 255)}
                    
                    for pred in ostatnie_wyniki_ai:
                        if float(pred['confidence']) > 0.50:
                            x, y, w, h = pred['x'], pred['y'], pred['width'], pred['height']
                            if h >= w: continue
                            
                            szerokosc = w
                            wysokosc = h
                            x1 = max(0, int(x - w / 2 + szerokosc * 0.05)) 
                            y1 = max(0, int(y - h / 2 + wysokosc * 0.05))
                            x2 = min(klatka_do_analizy.shape[1], int(x + w / 2 - szerokosc * 0.02))
                            y2 = min(klatka_do_analizy.shape[0], int(y + h / 2 - wysokosc * 0.05))
                            
                            wycinek = klatka_do_analizy[y1:y2, x1:x2]
                            
                            if wycinek.size > 0:
                                wycinek_duzy = cv2.resize(wycinek, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
                                szary = cv2.cvtColor(wycinek_duzy, cv2.COLOR_BGR2GRAY)
                                rozmyty = cv2.bilateralFilter(szary, 11, 17, 17)
                                _, binar = cv2.threshold(rozmyty, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
                                
                                kernel = np.ones((2, 2), np.uint8)
                                gotowa_tablica = cv2.erode(binar, kernel, iterations=1)
                                
                                cv2.imwrite("debug_tablica.jpg", gotowa_tablica)
                                
                                konfiguracja_ocr = "--psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
                                tekst = pytesseract.image_to_string(gotowa_tablica, config=konfiguracja_ocr)
                                czysty_tekst = re.sub(r'[^A-Z0-9]', '', tekst.upper())
                                
                                if len(czysty_tekst) >= 4:
                                    teraz = time.time()
                                    
                                    najlepsze_dopasowanie = 0
                                    for t in POSZUKIWANE_TABLICE:
                                        podobienstwo = difflib.SequenceMatcher(None, czysty_tekst, t).ratio() * 100
                                        if podobienstwo > najlepsze_dopasowanie:
                                            najlepsze_dopasowanie = podobienstwo
                                            
                                    procent_str = f"{najlepsze_dopasowanie:.0f}%"
                                    
                                    if czysty_tekst in POSZUKIWANE_TABLICE or najlepsze_dopasowanie >= 85:
                                        dane_na_wideo = {"tekst": f"{czysty_tekst} {procent_str}", "kolor": (0, 255, 0)}
                                        
                                        if czysty_tekst != ostatni_zapis["tablica"] or (teraz - ostatni_zapis["czas"] > 30):
                                            godzina = time.strftime("%H:%M:%S")
                                            print(f"🟢 BAZA: {czysty_tekst} (Match: {procent_str})")
                                            status_dla_strony = {"wiadomosc": f"✅ Autoryzowany: {czysty_tekst}", "typ": "ok", "procent": procent_str}
                                            historia_pojazdow.insert(0, {"tablica": czysty_tekst, "czas": godzina, "typ": "ok", "procent": procent_str})
                                            ostatni_zapis = {"tablica": czysty_tekst, "czas": teraz}
                                            
                                            threading.Thread(target=otworz_szlaban, daemon=True).start()
                                            
                                    else:
                                        dane_na_wideo = {"tekst": f"OBCY: {czysty_tekst} {procent_str}", "kolor": (0, 0, 255)}
                                        
                                        if czysty_tekst != ostatni_zapis["tablica"] or (teraz - ostatni_zapis["czas"] > 30):
                                            godzina = time.strftime("%H:%M:%S")
                                            print(f"🔴 OBCY: {czysty_tekst} (Match: {procent_str})")
                                            status_dla_strony = {"wiadomosc": f"🚨 UWAGA: OBCY ({czysty_tekst})", "typ": "alarm", "procent": procent_str}
                                            historia_pojazdow.insert(0, {"tablica": czysty_tekst, "czas": godzina, "typ": "alarm", "procent": procent_str})
                                            ostatni_zapis = {"tablica": czysty_tekst, "czas": teraz}

                                    if len(historia_pojazdow) > 10:
                                        historia_pojazdow.pop()
            except Exception:
                pass
        time.sleep(0.5)

threading.Thread(target=pracownik_ai, daemon=True).start()

def generuj_wideo():
    ostatnio_wyslana = None
    while True:
        if najnowsza_klatka is not None and najnowsza_klatka is not ostatnio_wyslana:
            img_do_wysylki = najnowsza_klatka.copy()
            ostatnio_wyslana = najnowsza_klatka
            if ostatnie_wyniki_ai is not None:
                for pred in ostatnie_wyniki_ai:
                    if float(pred['confidence']) > 0.50:
                        x, y, w, h = pred['x'], pred['y'], pred['width'], pred['height']
                        if h < w:
                            lewygorny = (int(x - w/2), int(y - h/2))
                            prawydolny = (int(x + w/2), int(y + h/2))
                            
                            kolor = dane_na_wideo["kolor"]
                            tekst = dane_na_wideo["tekst"]
                            
                            cv2.rectangle(img_do_wysylki, lewygorny, prawydolny, kolor, 2)
                            rozmiar_tekstu, _ = cv2.getTextSize(tekst, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                            cv2.rectangle(img_do_wysylki, (lewygorny[0], lewygorny[1] - rozmiar_tekstu[1] - 10), (lewygorny[0] + rozmiar_tekstu[0], lewygorny[1]), kolor, -1)
                            cv2.putText(img_do_wysylki, tekst, (lewygorny[0], lewygorny[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            
            sukces, skomp = cv2.imencode('.jpg', img_do_wysylki, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
            if sukces:
                yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + skomp.tobytes() + b'\r\n')
        else:
            time.sleep(0.02)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generuj_wideo(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
def get_status():
    return jsonify({
        "aktualny": status_dla_strony,
        "historia": historia_pojazdow
    })

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, threaded=True, debug=False)