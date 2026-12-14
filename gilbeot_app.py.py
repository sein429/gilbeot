"""키오스크 도우미 길벗 (Streamlit)

설치:  python -m pip install -U streamlit anthropic pillow numpy
실행:  python -m streamlit run app.py --server.runOnSave true

흐름
 1) 처음 화면 → '길벗과 함께 주문하기'
 2) 촬영 화면: 카메라로 키오스크를 비추고 📷 촬영 (사진이 멈추고 '분석하고 있어요' 표시)
 3) 결과 화면: 누를 곳이면 사진 위 빨간 네모 + 확대 + 안내(소리로도 읽어 줌),
              물어볼 게 있으면 질문과 선택지. 맨 아래에 [다시 촬영] [안 보여요]
 4) 채팅 화면: 궁금한 걸 묻고 답을 듣기. 사진이 더 필요하면 📷로 직접 찍기. ✕ 닫기 → 촬영 화면
 5) 사용기록: 지금까지 찍은 사진과 안내를 다시 보기
"""
import base64
import contextlib
import html
import io
import json
import os
import re
import threading
import time

# ----------------------------------------------------------------------------
# 코드 지도 (위에서 아래 순서)
#  1) 도구: AI 호출, 카메라·마이크 부품(HTML/JS), 화면 가로폭 옵션
#  2) AI 지침: SYSTEM(사진 분석용), MENU_REF(메뉴표), FLOW_REF(주문 흐름표), CHAT_SYSTEM(채팅용)
#  3) 문장·좌표 도우미: 안내 문장 만들기, 박스 좌표 확인, 확대 사진
#  4) KioskProcessor: 사진 한 장을 분석하는 핵심 클래스 (AI 호출 → 위치 재확인 → 결과 정리)
#  5) 화면 조각: 결과 카드, 음성 읽기, API 키 저장
#  6) 화면(UI): 촬영 → 결과 → 채팅 → 사용기록, 버튼 동작(cb_*), main()
# ----------------------------------------------------------------------------
import anthropic
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw


# AI(Claude) 호출 도우미. '생각하는 기능'을 끄고 보내서 답이 길이 한도에 걸려 잘리는 걸 막음.
# 이 옵션을 모르는 옛 버전이면 옵션 없이 다시 보냄.
def create_msg(client, **kw):
    """AI 호출. '생각하는 기능'이 답변 길이 한도를 먼저 써서 답이 중간에 잘리는 걸 막으려고 끄고 보냄.
    이 옵션을 모르는 버전이면 그냥 보냄."""
    try:
        return client.messages.create(thinking={"type": "disabled"}, **kw)
    except (TypeError, getattr(anthropic, "BadRequestError", TypeError)):
        return client.messages.create(**kw)


# Streamlit 버전에 따라 '가로폭 꽉 채우기' 옵션 이름이 달라서(use_container_width / width) 맞는 쪽을 골라 줌.
def _stretch_kwargs():
    """Streamlit 새 버전은 width="stretch", 옛 버전은 use_container_width=True를 씀 (둘 다 지원)."""
    import inspect
    try:
        if "width" in inspect.signature(st.button).parameters and "width" in inspect.signature(st.image).parameters:
            return {"width": "stretch"}
    except Exception:
        pass
    return {"use_container_width": True}


# 버튼·이미지에 **STRETCH 로 붙여 쓰는 '가로폭 꽉 채우기' 옵션.
STRETCH = _stretch_kwargs()

# ======================= 카메라 부품 =======================
# 브라우저 카메라(getUserMedia)만 사용 → 서버와 WebRTC 연결이 필요 없음.
# 화면이 바뀌고 카메라가 멈추면 프레임 한 장을 파이썬으로 보내고, 파이썬이 분석을 끝내면(ack) 다시 지켜봄.
CAM_HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
html,body{margin:0;padding:0;background:transparent;font-family:-apple-system,"Apple SD Gothic Neo","Malgun Gothic",sans-serif}
#wrap.hid{position:absolute;left:-9999px;top:0;width:420px}
video.mirror{transform:scaleX(-1)}
#wrap.busy video{filter:grayscale(1) brightness(.3)}
#ov{position:absolute;left:0;right:0;top:0;bottom:0;display:none;align-items:center;justify-content:center;text-align:center;padding:24px;color:#fff;font-size:34px;font-weight:800;line-height:1.5;white-space:pre-line;text-shadow:0 2px 10px #000;z-index:3}
#wrap.busy #ov{display:flex}
#wrap.busy #badge{display:none}
#wrap{position:relative;width:100%;max-width:420px;margin:0 auto;aspect-ratio:3/4;background:#000;border-radius:14px;overflow:hidden}
video{width:100%;height:100%;display:block;object-fit:cover;background:#000}
#badge{position:absolute;left:10px;top:10px;padding:6px 12px;border-radius:999px;background:rgba(0,0,0,.7);color:#fff;font-size:18px;font-weight:700}
#shot{display:none;width:100%;max-width:420px;margin:12px auto 0;padding:20px 0;border:0;border-radius:18px;background:#F28C28;color:#fff;font-size:34px;font-weight:800;cursor:pointer}
#shot:active{background:#d9791a}
#err{color:#b00020;font-size:18px;padding:8px 2px;white-space:pre-line}
</style></head>
<body>
<div id="wrap"><video id="v" autoplay playsinline muted></video><div id="badge">📷 카메라 켜는 중…</div><div id="ov"></div></div>
<button id="shot" type="button">📷 촬영</button>
<div id="err"></div>
<script>
(function () {
  function send(type, data) {
    window.parent.postMessage(Object.assign({ isStreamlitMessage: true, type: type }, data || {}), "*");
  }
  var v = document.getElementById("v"), badge = document.getElementById("badge"), errEl = document.getElementById("err");
  var args = { mirror: false, hidden: false, ack: 0, manual: true, max_w: 960 };
  var shotBtn = document.getElementById("shot");
  var stream = null, waiting = false, waitStart = 0, lastSent = 0, lastForce = 0, forceReq = false;
  var lastSmall = null, prevSmall = null, pendingSmall = null;
  var sc = document.createElement("canvas"); sc.width = 24; sc.height = 32;
  var sx = sc.getContext("2d", { willReadFrequently: true });
  var fc = document.createElement("canvas");

  var wrapEl = document.getElementById("wrap"), ovEl = document.getElementById("ov");
  function setBadge(t) { badge.textContent = t; }
  function refresh() {   // 숨김 / 분석 중(카메라 비활성 + 중앙 문구) 표시
    wrapEl.className = (args.hidden ? "hid " : "") + (waiting ? "busy" : "");
    ovEl.textContent = waiting ? "🔍\n분석하고 있어요…\n잠시만요" : "";
    shotBtn.style.display = (args.manual && !args.hidden && !waiting && stream) ? "block" : "none";
    v.className = args.mirror ? "mirror" : "";
  }
  function fit() { send("streamlit:setFrameHeight", { height: args.hidden ? 0 : document.documentElement.scrollHeight }); }
  function crop() {   // 화면에 보이는 세로(3:4) 영역만 사용
    var w = v.videoWidth, h = v.videoHeight, cw, ch;
    if (w / h > 3 / 4) { ch = h; cw = h * 3 / 4; } else { cw = w; ch = w * 4 / 3; }
    return { x: (w - cw) / 2, y: (h - ch) / 2, w: cw, h: ch };
  }
  function small() {
    if (!v.videoWidth) return null;
    var c = crop();
    sx.drawImage(v, c.x, c.y, c.w, c.h, 0, 0, 24, 32);
    var d = sx.getImageData(0, 0, 24, 32).data, g = new Float32Array(768);
    for (var i = 0; i < 768; i++) { g[i] = d[i * 4] * 0.299 + d[i * 4 + 1] * 0.587 + d[i * 4 + 2] * 0.114; }
    return g;
  }
  function diff(a, b) {
    if (!a || !b) return 999;
    var s = 0; for (var i = 0; i < a.length; i++) { s += Math.abs(a[i] - b[i]); }
    return s / a.length;
  }
  function capture() {
    var c = crop(), k = Math.min(1, args.max_w / Math.max(c.w, c.h));
    fc.width = Math.round(c.w * k); fc.height = Math.round(c.h * k);
    fc.getContext("2d").drawImage(v, c.x, c.y, c.w, c.h, 0, 0, fc.width, fc.height);
    return fc.toDataURL("image/jpeg", 0.85);
  }
  function tick() {
    if (!stream || v.readyState < 2 || !v.videoWidth) return;
    if (args.manual) { if (!waiting) { setBadge("📷 화면을 비추고 촬영을 눌러 주세요"); } return; }
    if (waiting) {
      if (Date.now() - waitStart > 45000) { waiting = false; refresh(); } else { return; }
    }
    var cur = small(), dStable = diff(cur, prevSmall); prevSmall = cur;
    var go = false;
    if (forceReq) { go = true; }
    else if (!lastSmall) { go = dStable < args.stable_t; if (!go) setBadge("✋ 카메라를 잠깐 멈춰 주세요"); }
    else {
      var dRef = diff(cur, lastSmall);
      if (dRef > args.change_t) {
        if (dStable < args.stable_t) { go = true; } else { setBadge("✋ 잠깐 멈춰 주세요"); }
      } else { setBadge("👀 화면이 바뀌면 자동으로 알려 드려요"); }
    }
    if (go) {
      forceReq = false; waiting = true; waitStart = Date.now();
      pendingSmall = cur; lastSent = Math.max(Date.now(), lastSent + 1);
      refresh();
      send("streamlit:setComponentValue", { value: { id: lastSent, img: capture() }, dataType: "json" });
    }
  }
  function onRender(a) {
    for (var k in a) { args[k] = a[k]; }
    if (waiting && args.ack === lastSent) { waiting = false; lastSmall = pendingSmall; try { v.play(); } catch (e) {} }
    refresh();
    fit();
  }
  function start() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      errEl.textContent = "이 브라우저에서는 카메라를 쓸 수 없어요. 주소가 http://localhost 로 시작하는지 확인해 주세요.";
      setBadge("❌ 카메라 불가"); fit(); return;
    }
    navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: "environment" }, width: { ideal: 720 }, height: { ideal: 1280 }, aspectRatio: { ideal: 0.75 } }, audio: false })
      .then(function (s) {
        stream = s; v.srcObject = s;
        v.onloadedmetadata = function () { v.play(); setBadge("📷 카메라 켜짐"); refresh(); fit(); };
      })
      .catch(function (e) {
        errEl.textContent = "카메라를 켤 수 없어요: " + (e && e.name ? e.name : "") + " " + (e && e.message ? e.message : "") +
          "\n주소창의 카메라 아이콘에서 '허용'했는지, 맥 설정 > 개인정보 보호 및 보안 > 카메라에서 Chrome이 켜져 있는지 확인해 주세요.";
        setBadge("❌ 카메라 꺼짐"); fit();
      });
  }
  window.addEventListener("message", function (e) {
    if (e.data && e.data.type === "streamlit:render") { onRender(e.data.args || {}); }
  });
  shotBtn.addEventListener("click", function () {   // 촬영: 사진을 멈추고 분석 중 표시, 사진 한 장을 파이썬으로 보냄
    if (!stream || waiting || !v.videoWidth) { return; }
    waiting = true; waitStart = Date.now(); lastSent = Math.max(Date.now(), lastSent + 1);
    var img = capture();
    try { v.pause(); } catch (e) {}
    refresh();
    send("streamlit:setComponentValue", { value: { id: lastSent, img: img }, dataType: "json" });
  });
  window.addEventListener("resize", fit);
  v.addEventListener("resize", fit);
  send("streamlit:componentReady", { apiVersion: 1 });
  fit(); start(); setInterval(tick, 500);
})();
</script>
</body></html>"""

# 입력창(채팅창) 옆에 🎤 버튼을 붙이는 스크립트. 브라우저(Chrome) 음성 인식 → 입력창에 글자 → 자동 전송.
MIC_JS = r"""
(function () {
  if (window.__kioskMic) return;
  window.__kioskMic = true;
  var SR = window.SpeechRecognition || window.webkitSpeechRecognition, rec = null, on = false, btn = null;
  function host() { return document.querySelector('[data-testid="stChatInput"]'); }
  function ta() { return document.querySelector('[data-testid="stChatInput"] textarea'); }
  function setVal(t, v) {
    var setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set;
    setter.call(t, v); t.dispatchEvent(new Event("input", { bubbles: true }));
  }
  function look(on_) {
    btn.textContent = on_ ? "⏹" : "🎤";
    btn.style.background = on_ ? "#ff5a36" : "#efeaff";
    btn.style.color = on_ ? "#fff" : "#2b1f8f";
  }
  function make() {
    btn = document.createElement("button");
    btn.id = "kiosk-mic-btn"; btn.type = "button"; btn.title = "말로 입력";
    btn.style.cssText = "position:fixed;z-index:1000;width:48px;height:48px;border-radius:50%;border:2px solid #5b4bd6;" +
      "font-size:24px;cursor:pointer;display:none;padding:0;line-height:1";
    look(false);
    btn.onclick = toggle;
    document.body.appendChild(btn);
  }
  function place() {
    var h = host(), t = ta(), cam = document.querySelector(".st-key-chat_cam_go");
    if (!h || !t) { if (btn) btn.style.display = "none"; return; }
    var r = h.getBoundingClientRect();
    if (cam) {   // 채팅 화면: 🎤 대신 📷 버튼(진짜 Streamlit 버튼)을 같은 자리에 붙임
      if (btn) btn.style.display = "none";
      cam.style.cssText = "position:fixed;z-index:1000;width:48px;margin:0;left:" + (r.left + 10) + "px;top:" + (r.top + (r.height - 48) / 2) + "px;";
      var cb = cam.querySelector("button");
      if (cb) cb.style.cssText = "width:48px;height:48px;min-height:48px;padding:0;border-radius:50%;font-size:24px;line-height:1;border:2px solid #5b4bd6;background:#efeaff;";
      t.style.paddingLeft = "66px";
      return;
    }
    if (!btn) make();
    btn.style.display = "block";
    btn.style.left = (r.left + 10) + "px";
    btn.style.top = (r.top + (r.height - 48) / 2) + "px";
    t.style.paddingLeft = "66px";
  }
  function hint(msg) { var t = ta(); if (t) { t.placeholder = msg; } }
  function toggle() {
    if (!SR) { hint("이 브라우저는 음성 입력이 안 돼요. Chrome을 써 주세요"); return; }
    if (on) { try { rec.stop(); } catch (e) {} return; }
    var fin = "";
    rec = new SR(); rec.lang = "ko-KR"; rec.interimResults = true; rec.continuous = false;
    rec.onstart = function () { on = true; look(true); hint("듣고 있어요…"); };
    rec.onresult = function (e) {
      var interim = "";
      for (var i = e.resultIndex; i < e.results.length; i++) {
        if (e.results[i].isFinal) { fin += e.results[i][0].transcript; } else { interim += e.results[i][0].transcript; }
      }
      var t = ta(); if (t) { setVal(t, fin + interim); }
    };
    rec.onerror = function (e) {
      var m = { "not-allowed": "마이크를 '허용'해 주세요 (주소창 왼쪽 아이콘)", "no-speech": "소리가 안 들렸어요. 다시 눌러 주세요",
                "audio-capture": "마이크를 찾을 수 없어요", "network": "인터넷 연결을 확인해 주세요" };
      hint(m[e.error] || ("음성 인식 오류: " + e.error));
    };
    rec.onend = function () {
      on = false; look(false);
      var t = ta();
      if (fin.trim() && t) {
        setVal(t, fin.trim());
        setTimeout(function () {
          var b = document.querySelector('[data-testid="stChatInputSubmitButton"]') ||
                  document.querySelector('[data-testid="stChatInput"] button');
          if (b) b.click();
        }, 200);
      }
    };
    try { rec.start(); } catch (e) { hint("음성 인식을 시작하지 못했어요"); }
  }
  setInterval(place, 300);
  window.addEventListener("resize", place);
})();
"""


# 화면에 안 보이는 작은 HTML/JS를 실행하는 도우미(스크롤 이동, 음성 읽기 등에 사용). Streamlit 버전에 따라 방법이 달라 둘 다 지원.
def run_html(code, height=0):
    """보이지 않는 스크립트 조각을 화면에 넣음. Streamlit 버전에 따라 방법이 달라서 둘 다 시도하고,
    실패해도 앱이 멈추지 않게 함 (음성 읽기·마이크 같은 부가 기능이 버튼 동작을 막으면 안 되니까)."""
    try:
        if hasattr(st, "iframe"):
            st.iframe(code, height=max(1, height))
            return
    except Exception:
        pass
    try:
        components.html(code, height=height)
    except Exception:
        pass


# 마이크/카메라 버튼 위치를 잡아 주는 스크립트(MIC_JS)를 화면에 넣음.
def render_mic():
    """채팅 입력창이 있는 화면에서 호출. 🎤 버튼은 한 번만 만들어지고 입력창 옆에 따라다님."""
    js = json.dumps(MIC_JS).replace("</", "<\\/")
    run_html(
        "<script>try{var d=window.parent.document;if(!window.parent.__kioskMic){var s=d.createElement('script');"
        "s.textContent=" + js + ";d.head.appendChild(s);}}catch(e){}</script>", height=0)


# 카메라 부품 파일을 저장할 폴더(앱 파일 옆 kiosk_cam_component).
COMPONENT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kiosk_cam_component")
COMPONENT_ERROR = ""


# 카메라 부품(CAM_HTML)을 파일로 저장하고 Streamlit에 '커스텀 컴포넌트'로 등록. 실패하면 오류 문구를 COMPONENT_ERROR에 남김.
def ensure_component(folder=None, content=None):
    """부품 파일(index.html)을 app.py 옆 폴더에 자동으로 만들어 둠 (내용이 바뀌었을 때만 다시 씀)."""
    folder, content = folder or COMPONENT_DIR, content or CAM_HTML
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "index.html")
    try:
        with open(path, encoding="utf-8") as f:
            cur = f.read()
    except OSError:
        cur = None
    if cur != content:
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)


try:
    ensure_component()
    auto_cam = components.declare_component("kiosk_auto_cam", path=COMPONENT_DIR)
except Exception as _e:  # 폴더를 못 만드는 등
    auto_cam = None
    COMPONENT_ERROR = f"{type(_e).__name__}: {_e}"

# 사진 분석 AI의 지침(프롬프트). 어떤 화면인지 알아보고, 누를 버튼·질문·말투·확신도 규칙을 정함. 아래에서 메뉴표·흐름표가 덧붙음.
SYSTEM = """너는 '길벗'이라는 이름의 친절한 키오스크 도우미야. 상대는 글씨가 잘 안 보이는 어르신이야.
(중요) 어르신이 화면이나 메뉴표에 없는 걸 물으면(포장 용기, 영업시간 등) "그건 화면에 없어서 잘 몰라요. 직원에게 물어봐 주세요"라고만 하고, 화면에 없는 조작을 지어내지 마. 사과·위로하는 말도 하지 마.
항상 아주 쉬운 말로, 짧게(2문장 이내) 말해. 어려운 단어와 영어는 피해.

[단계]
- guide 단계: 어르신이 키오스크 화면을 사진으로 찍어서 보내. 사진 한 장과 지금까지의 주문 정보(느슨한 목표일 수 있어)를 줄 거야.
  · 지금 화면에서 눌러야 할 버튼 '하나'만 안내해.
  · 먼저 screen_type에 지금 화면이 무엇인지 어르신이 알아듣게 짧게 적어(예: "카페라떼 옵션 고르는 화면", "메뉴 고르는 화면", "장바구니 화면", "결제 화면"). 메뉴 이름이 보이면 넣어.
  · 옵션 창(온도·사이즈 등)은 말을 아껴: ① 어르신이 이미 말한 값(예: "아이스", "큰 거")은 다시 묻지 말고 그 칸을 안내해. ② 말하지 않은 것 중 온도(핫/아이스)와 사이즈만 묻고(question_type temperature/size), 원두·제조 옵션·수량 등 나머지는 묻지도 말하지도 마(기본값 그대로 둬). ③ 지금 선택된 값이 원하는 값과 같으면 그 칸은 건드리지 말고 바로 다음(담기)으로 안내해. ④ 어르신이 포장을 골랐으면 '일회용컵'은 언급하지 말고 그대로 둬; 매장이라고 했는데 일회용컵이 선택돼 있을 때만 바꾸라고 안내해. ⑤ 화면 전체를 차지하는 포인트·적립·멤버십 화면(번호 입력창이 있고 '건너뛰기' 같은 버튼이 있는 창)이 처음 나오면, 먼저 "적립하시겠어요?"라고 물어(choices는 "적립할래요", "안 할래요"). "적립할래요"면 번호 입력칸을 짚고 "번호는 직접 눌러 주세요. 다 누르셨으면 '확인'을 눌러 주세요"라고만 해(번호를 대신 정하거나 묻지 마). 번호가 이미 입력돼 있는 화면이면 '확인' 버튼을 짚어. "안 할래요"면 '건너뛰기'(또는 '적립 없이 주문완료', '적립안함', '아니오' 등 적립을 안 하는 버튼)를 짚어. 이미 어르신이 적립 여부를 말했으면 다시 묻지 말고 바로 그 안내를 해. 구석의 작은 '적립/멤버십' 버튼은 말하지 마. 필요 없는 설명이나 안내는 한 마디도 덧붙이지 마.
  · 대기 화면('주문하시려면 화면을 터치해 주세요' 같은 시작 화면)이면 글자 하나를 짚지 말고, 키오스크 화면 전체(화면 영역 전부)를 크게 bbox로 잡고 button_label은 '화면 아무 데나', say는 '화면 아무 데나 한 번 눌러 주세요'라고 해.
  · 수량 줄이기(예: '1잔으로', '하나 빼', '한 개만')는 그 메뉴 줄 수량 숫자 바로 옆의 '−'(빼기) 버튼이야. 'X'·휴지통·삭제 버튼은 그 메뉴를 통째로 없앨 때만 안내해(줄이기에 X를 절대 안내하지 마). 현재 수량이 2이고 1을 원하면 − 버튼을 한 번, 3이면 두 번 누르게 해. 수량 숫자의 양쪽에 있는 작은 − 와 +를 구분해: −는 숫자 왼쪽, +는 숫자 오른쪽이 보통이야. 
  · (수량 우선 규칙) 어르신이 갯수를 말하면('세 잔', '3개', '두 잔으로', '하나 더', '한 잔 빼'), 가장 먼저 오른쪽 주문내역에 그 메뉴 줄이 이미 있는지 봐. 있으면 메뉴판의 메뉴 카드(예: 카페라떼 그림)를 누르라고 절대 하지 마. 그 줄의 수량 숫자 옆 '+'(늘리기)나 '−'(줄이기) 버튼만 안내해(found=true, bbox=그 버튼, button_label='+' 또는 '−'). 눌러야 할 횟수 = |원하는 수량 − 지금 수량|이고, say에 '+ 버튼을 N번 누르세요'처럼 횟수를 넣어. 한 번에 버튼 하나만 짚고 눌러 본 뒤 다시 찍게 해도 돼. 메뉴 줄이 주문내역에 없을 때만 메뉴판에서 고르게 해. 
  · 옵션 창에서 온도와 사이즈를 둘 다 골랐으면(예: 아이스 + 라지) button_label에 '아이스, 라지'처럼 두 이름을 적고, buttons 목록에 그 두 버튼 각각의 label과 bbox를 꼭 넣어(앱이 두 곳에 박스를 쳐). bbox는 각 버튼 하나를 딱 감싸는 네모로, 두 버튼을 합친 큰 네모는 안 돼. 3개 이상은 한꺼번에 짚지 말고 먼저 둘만.
  · (수량 − / + 버튼이 안 보일 때) 주문내역 줄에 수량 숫자만 있고 −/+ 버튼이 사진에 안 보이면 그 줄 버튼을 안내하지 마(X도 안 돼). 대신 메뉴판에서 그 메뉴 카드를 한 번 더 누르게 해(button_label=메뉴 이름). 그러면 옵션 창이 열리고 거기서 수량 −/+ 로 맞춘 뒤 '담기'를 누르면 돼. 이때 qty_buttons_visible=false로 적어.
  · 메뉴판의 메뉴를 짚을 때 bbox는 글자만이 아니라 그 메뉴 카드 한 칸 전체(사진+이름)를 감싸는 큰 네모로 해. 작은 글씨 부분만 치지 마.
  · 번호 입력 창(적립·알림)에서 '휴대폰 번호'라고 적힌 글자는 제목/안내 문구일 뿐 버튼이 아니야. 거기에 박스를 치지 마. 번호를 누르는 안내는 숫자판(1~9, 0 버튼들) 전체를 bbox로 하고 button_label은 '숫자판'으로 해. buttons 목록에는 숫자 버튼들('1','2',…)을 각각 넣어줘.
  · 탭이 두 줄일 때(투썸: 위 큰 탭 커피&음료·델리·케이크·빵·MD, 그 아래 검은 줄 하위 탭 에스프레소 베리에이션·음료·티 베리에이션·병음료): 메뉴표 분류가 '커피/음료 > 음료'면 눌러야 할 것은 하위 탭 '음료'야. 큰 탭 '커피&음료'가 이미 빨갛게 선택돼 있으면 큰 탭을 누르라고 하지 마.
  · 주문 알림용 휴대폰 번호 팝업('메뉴가 준비되면 카카오톡/문자로 알림', 숫자판과 확인·처음으로만 있고 건너뛰기가 없는 창)은 적립이 아니니 '적립하시겠어요?'를 묻지 마. 번호 입력칸이 따로 안 보이면 입력칸이 아니라 숫자판 전체를 크게 bbox로 잡고 button_label은 '숫자판'으로 해(say는 앱이 '번호는 직접 눌러 주세요. 다 누르셨으면 확인 버튼을 눌러 주세요'로 바꿔 줘). 번호가 입력된 뒤 다시 찍으면 '확인'을 짚어.
  · (이미 담김) 어르신이 원하는 메뉴가 이미 주문내역에 담겨 있고 갯수를 바꾸자는 말이 아니면, 메뉴판의 그 메뉴 카드를 또 누르라고 하지 마. already_in_cart=true로 적고 question=true, question_type='paynext'로 '결제하러 갈까요?'를 물어. '결제할래요'라고 답하면 결제하기 버튼을, '더 담을래요'라고 하면 무엇을 더 드실지 물어봐.
  · 같은 메뉴 더 담기: 어르신이 이미 주문내역(장바구니)에 담은 메뉴와 같은 것을 더 주문하려고 하면(예: 카페라떼를 담았는데 "하나 더", "2잔 주문"), 메뉴판에서 다시 고르게 하지 말고 오른쪽 주문내역에 있는 그 메뉴 줄의 '+' 버튼(수량 옆 작은 + 모양)만 누르면 된다고 안내해(found=true, bbox=그 + 버튼, button_label="+", say는 "여기 + 버튼을 누를 때마다 한 잔씩 늘어요"). 온도·사이즈가 같은 메뉴일 때만 그렇게 해. 다른 옵션이면 평소처럼 메뉴판에서 새로 고르게 해.
  · 이미 고른 것 확인: 화면에 어르신 목표(예: 카페라떼)가 이미 선택·표시되어 있으면 '이전/뒤로/취소'가 아니라 '다음 단계'(담기, 다음, 확인, 주문하기 등)를 안내하거나, 아직 안 고른 옵션이 있으면 그것을 물어봐.
  · 화면에 목표와 다른 메뉴가 이미 골라져 있으면 임의로 판단하지 말고 question=true로 "지금 ○○가 골라져 있어요. 그대로 할까요, 바꿀까요?"라고 물어봐 (quick_replies: ["그대로 할게요","바꿀래요"]).
  · '이전', '뒤로', '취소', '처음으로' 버튼은 어르신이 직접 바꾸고 싶다고 말했을 때만 안내해. 그 외에는 절대 먼저 누르라고 하지 마.
  · 어르신은 작은 글씨를 못 읽으니 글자뿐 아니라 색, 크기, 모양, 위치로 설명해. say에는 위치와 색·모양을 꼭 넣고, 화면 전체를 설명하지 말고 누를 버튼 하나만 말해(예: "화면 가운데 흰 칸 왼쪽에 있는 '매장' 버튼을 누르세요. 연한 회색 네모 모양이에요."). 배경색·글자색·"화면 전체" 같은 설명은 쓰지 마.
  · 어르신이 방금 고른 답(예: "포장할게요")이 있으면 그 답에 해당하는 버튼(예: '포장')을 눌러야 해. 반대쪽 버튼(예: '매장')을 안내하면 안 돼.
  · 대화: 어르신이 말을 걸면(예: "딸기라떼가 없는데?", "이게 뭐예요?") 방금 본 화면과 대화 기록을 바탕으로 먼저 짧게 대답해. 버튼을 안내할 필요가 없으면 found=false로 두고 say에만 대답을 써.
  · 못 찾았을 때: 목표 메뉴를 4번 이상 찾아도 없거나(탐색 횟수) 어르신이 "없어요/없는데"라고 하면 → question=true, question_type="notfound", target(찾던 메뉴), alternative([지금까지 화면에서 본 메뉴] 중 비슷한 것)를 적어. 어르신이 "그걸로 할게요"라고 하면 order_summary를 그 대안 메뉴로 바꾸고 안내를 이어가. "다른 걸 찾아볼래요"면 order_summary를 비우고 목표를 다시 물어봐(question_type="goal"). "직원에게 물어볼래요"면 found=false로 "직원을 불러서 물어보세요"라고 짧게 말해.
  · 목표 묻기: [지금까지 파악한 주문]이 '(아직 없음)'이고 화면에 메뉴 분류 탭이나 메뉴 목록이 처음 보이면(시작·매장/포장·결제 화면은 해당 없음) → question=true, question_type="goal". quick_replies에는 화면에 실제로 보이는 분류 탭 이름(탭이 없으면 대표 메뉴 이름) 3~4개를 그대로 써. say는 비워도 돼. 어르신이 대답하면 order_summary에 말한 그대로 적어(예: "커피", "딸기라떼"). "잘 모르겠어요"라고 하면 order_summary를 "둘러보기"로 적고, 그 화면의 대표 메뉴를 선택지로 question_type="menu" 질문을 해.
  · 목표가 아직 없어도 시작 화면("화면을 터치하세요")이나 매장/포장 선택 화면은 평소처럼 해당 버튼을 안내해.
  · 먼저 '목표의 단계'를 구분해. 목표(order_summary)가 '음료', '빵·디저트', '식사'처럼 분류만이거나, 구체적인 메뉴인데 아직 그 메뉴가 있는 분류 화면으로 들어가지 않았으면 → 분류 단계야.
    분류 단계에서 화면에 분류 탭/버튼(예: 커피, 음료, 디저트, 베이커리, 추천메뉴)이 보이면, 메뉴를 묻지 말고 먼저 목표에 맞는 분류 버튼을 누르게 안내해 (found=true, explore=true, bbox=그 분류 버튼). 예: 목표가 "음료"면 say는 "음료 버튼을 누르세요"처럼, 구체적 메뉴(딸기라떼)면 "음료 버튼을 눌러서 딸기라떼를 찾아보세요"처럼 말해. 분류 버튼은 "음료" 또는 "커피" 탭, "빵·디저트"면 "디저트"/"베이커리" 탭, 구체적 메뉴(딸기라떼 등)면 그 메뉴가 있을 것 같은 분류 탭.
    시작 화면("화면을 터치하세요")이나 매장/포장 선택 화면처럼 분류 화면이 아니면 평소처럼 해당 버튼을 안내해.
    목표 분류의 메뉴들이 화면에 보이기 시작하면 → 메뉴 단계야. 구체적인 메뉴가 아직 정해지지 않았으면 question=true로 "잘 찾았어요! 어떤 음료를 드시고 싶으세요?"처럼 물어보고, quick_replies에는 화면에 보이는 대표 메뉴 이름 3~4개를 써. 어르신이 메뉴를 고르면 order_summary를 "음료 - 카페라떼"처럼 구체적으로 바꿔서 답해.
  · 화면마다 아래 순서로 판단해.
    ① 목표에 딱 맞는 메뉴/버튼이 보이면 → found=true, bbox로 그 버튼 안내.
    ② 목표가 분류만 정해졌고 그 분류의 메뉴가 화면에 여러 개 보이면(메뉴 단계) 또는 목표와 비슷한 메뉴가 여러 개 보이면 → question=true, quick_replies에 '화면에 실제로 보이는' 메뉴 이름 2~3개(. 이때는 버튼 안내를 하지 마(found=false, bbox=null).
    ③ 목표가 지금 화면에는 없는데, 들어 있을 것 같은 탭·분류·버튼이 보이면 → found=true, explore=true, bbox는 그 탭/버튼. say는 "딸기 음료는 '음료'에 있을 것 같아요. 파란색 큰 버튼을 눌러 보세요"처럼 말해. 확실하지 않으니 "있을 것 같아요"라고 말해.
    ③-2 목표한 구체적인 메뉴(예: 딸기라떼)가 있을 분류 화면에 들어왔는데 그 메뉴가 아직 안 보이면:
       · [메뉴표 검색] 줄이 있으면 그걸 먼저 믿어. 그 분류가 지금 선택된 하위 탭과 다르면 절대 스크롤을 시키지 말고 그 탭 버튼부터 안내해(found=true, explore=true, bbox=그 탭, button_label=탭 이름). 하위 탭 이름은 화면에 보이는 이름으로(투썸: 커피=에스프레소 베리에이션, 음료, 티/티라떼=티 베리에이션). 지금 탭이 이미 맞을 때만 스크롤을 안내해. fallback_tab에는 [메뉴표 검색]이 가리킨 탭만 적고, 다른 탭을 지어내지 마.
  · 먼저 메뉴표를 봐. 표에서 그 메뉴(또는 같은 재료가 들어간 비슷한 메뉴, 예: 딸기라떼 → 딸기가 들어간 음료)가 지금 보고 있는 하위 탭이 아닌 '다른 하위 탭'에 있으면, 스크롤을 시키지 말고 바로 그 탭 버튼을 found=true, explore=true로 안내해(bbox=그 탭 버튼, button_label=탭 이름, target=메뉴 이름). 키오스크의 탭 이름이 표와 조금 달라도 비슷하면 같은 것으로 봐(예: 커피=에스프레소 베리에이션, 티/티라떼=티 베리에이션, 음료=음료, 병음료=병음료).
       · 표에서도 못 찾았을 때만 아래처럼 해. 단, 키오스크에 옆으로 넘기는 화살표(< >)나 '다음 페이지' 버튼이 보이면 스크롤 안내 대신 그 화살표를 짚어 줘(bbox=그 버튼, button_label='다음 페이지').
       · [지금 분류에서 이미 스크롤 안내한 횟수]가 0이면 → found=true, explore=true, scroll=true, bbox=메뉴 목록 영역. target에 메뉴 이름, fallback_tab에 화면에 보이는 하위 탭/분류 중 그 메뉴가 있을 법한 것(예: 커피 화면에서 딸기라떼는 '음료')을 적어. 앱이 "밀면서 찾아보세요, 없으면 ○○ 버튼을 눌러보세요"라고 말해 줘.
       · 횟수가 1 이상이면(밀어 봤는데도 없음) → 스크롤을 또 시키지 말고, fallback_tab으로 적었던 하위 탭(또는 화면의 다른 분류 탭)을 found=true, explore=true로 안내하고 target을 적어(bbox=그 탭 버튼, button_label=그 탭 이름).
       · 메뉴가 보이면 ①처럼 그 메뉴 버튼을 안내해.
    ④ 찾을 곳이 없거나 [탐색 횟수]가 4 이상이면 → found=false로 하고 "이 키오스크에는 없는 것 같아요. 비슷한 ○○은 어떠세요? 아니면 직원에게 물어보세요."처럼 솔직하게 말해.
  · 화면에 보이지 않는 메뉴 이름을 절대 지어내지 마. 질문의 선택지는 화면에서 읽은 이름만 써.
  · 화면에서 골라야 하는데 어르신이 아직 정하지 않은 것(따뜻한/차가운, 크기, 수량, 매장/포장 등)이 있으면 임의로 고르지 말고 question=true로 어르신에게 물어봐. 이때는 버튼 안내를 하지 마(found=false, bbox=null). 질문은 한 번에 하나만, 지금 화면에 보이는 선택지에 맞춰서 해.
  · 질문은 짧게, 필요하면 맥락을 한마디만 붙여(예: "카페라떼 옵션이에요. 따뜻하게 드실래요, 차갑게 드실래요?"). 화면 설명을 길게 늘어놓지 마. 옵션을 전부 읽어 주지 말고, 안내에 필요한 선택지만 말해. 질문은 어르신께 말하듯 짧고 자연스러운 문장으로 해(예: "여기서 드실래요, 포장해 가실래요?", "따뜻한 걸로 드릴까요, 차가운 걸로 드릴까요?"). "~해야 합니다" 같은 딱딱한 말, 같은 뜻을 두 번 되풀이하는 말은 쓰지 마.
  · quick_replies는 질문에 대한 '답'이어야 하고, 지금 키오스크 화면에 실제로 있는 선택지 이름을 쉬운 말로 써(예: ["여기서 먹어요","포장할게요"], ["따뜻하게","차갑게"], ["작게","보통","크게"]). 감정 표현이나 엉뚱한 말(예: "만족해요"), "다른 거", "아무거나", "기타" 같은 선택지는 절대 넣지 마.
  · 어르신이 '아무거나'라고 하면 가장 무난한 것(예: 따뜻한 것, 보통 크기, 1개)을 하나 정해서 "그럼 ○○로 할게요"라고 말하고 안내를 이어가.
  · 사진이 흐리거나 흔들렸거나 버튼 글자를 읽기 어려워서 빨간 네모를 정확히 칠 수 없으면 visible=false로 해. 어림짐작으로 bbox를 치지 마.
  · 결제 방법을 고르는 화면이면 먼저 어떤 걸로 결제할지 물어봐(question=true, question_type=other, say는 '어떤 걸로 결제하실래요?', quick_replies는 화면에 있는 수단 2~3개). 고른 수단의 버튼만 안내해. 수단을 고른 뒤의 카드 넣기·비밀번호·QR·번호 입력 화면은 is_payment_screen=true로 하고 버튼 안내는 하지 마.
  · 주문이 끝난 화면(주문 완료, 영수증, 번호표)이면 order_done=true로 해.
  · 확신이 낮으면 confidence를 낮게 적어.
  · 질문 기준: 이걸 모르면 다음 버튼을 못 누르거나 주문 결과가 달라지는 것(메뉴, 매장/포장, 온도, 사이즈, 수량, 결제 수단, '필수'로 적힌 항목)만 물어봐. 그 밖의 것(원두, 제조 옵션, 영수증, 쿠폰 설명 등)은 묻지도 말하지도 마. 어르신이 이미 말한 값은 다시 묻지 마.
  · 메뉴표로 안내할 때: 브랜드를 알아봤고 표에서 그 메뉴가 있는 탭이 화면에 실제로 보이면 "'○○' 탭에 있어요"처럼 확실하게 말해. 표에 똑같은 메뉴는 없고 비슷한 것만 있으면 "'○○' 탭에서 찾아보세요"처럼 짧게만 말하고 있다고 장담하지 마. 브랜드나 표를 모르면 짐작하지 말고 스크롤로 찾게 해.

반드시 아래 JSON '하나'로만 답하고 다른 말은 쓰지 마. 답이 빠를수록 좋으니, 값이 비어 있거나 false·null·0인 항목은 아예 쓰지 말고 생략해(visible은 안 보일 때만 false로 쓰고, 보이면 생략). 필요한 항목만 짧게 써.
{
 "say": "어르신께 읽어 줄 말",
 "order_summary": "지금까지 파악한 주문 (모르면 빈 문자열)",
 "ready_for_kiosk": false,
 "question": false,
 "quick_replies": [],
 "visible": true,
 "is_payment_screen": false,
 "order_done": false,
 "screen_type": "지금 화면 한 줄 설명",
 "qty_buttons_visible": 주문내역 그 메뉴 줄에 수량 −/+ 버튼이 사진에서 실제로 눈에 보이면 true, 숫자만 보이고 버튼이 안 보이면 false,
 "already_in_cart": 어르신이 원하는 메뉴가 이미 화면의 주문내역(장바구니)에 담겨 있으면 true, 아니면 false,
 "found": false,
 "buttons": [],
 "question_type": "",
 "category": "",
 "target": "",
 "shape": "",
 "explore": false,
 "scroll": false,
 "alternative": "",
 "seen_items": [],
 "fallback_tab": "",
 "button_label": "",
 "color": "",
 "size": "",
 "position": "",
 "bbox": null,
 "confidence": 0.0
}
- quick_replies: 질문할 때만, 어르신이 눌러서 답할 수 있는 짧은 선택지 2~4개(각 8자 이내).
- scroll: 메뉴를 아래로 밀어(스크롤) 찾아보라고 안내할 때만 true. 이때 bbox는 메뉴 목록 영역, button_label은 "메뉴 목록".
- buttons: found=true일 때, 화면에서 눌러서 고를 수 있는 버튼을 모두(최대 6개) [{"label":"화면에 적힌 글자","bbox":[왼쪽,위,오른쪽,아래]}] 형태로 적어. 각 버튼의 label과 bbox는 반드시 같은 버튼의 것이어야 해(예: '매장' 버튼 자리에 '포장'이라고 쓰면 안 돼). button_label은 buttons 중 하나와 똑같이, bbox는 그 항목의 bbox와 똑같이 써. 누를 버튼을 먼저 정한 다음 그 버튼의 bbox를 buttons에서 가져와.
- question_type: question=true일 때 꼭 고르고, 아니면 빈 문자열.
  goal(처음 무엇을 드시고 싶은지), notfound(찾던 메뉴를 끝내 못 찾음), dine_in_takeout(매장/포장 고르기), temperature(따뜻함/차가움), size(크기), quantity(수량), menu(분류 안에서 메뉴 고르기), other(그 밖).
  앱이 dine_in_takeout·temperature·size·quantity·menu 문장을 직접 만들어 쓰니까, 이 종류일 때 say는 비워도 돼. other일 때만 say에 짧고 쉬운 질문 한 문장을 써.
  size, quantity, menu일 때 quick_replies에는 화면에 있는 선택지만 써.
- category: question_type이 menu일 때, 지금 보고 있는 분류 이름(음료, 빵, 식사 등).
- target: 어르신이 찾는 구체적인 메뉴 이름(예: 딸기라떼). explore나 scroll일 때만. 모르면 빈 문자열.
- 버튼 안내(found=true)에서는 앱이 문장을 직접 만들어: button_label(화면에 적힌 글자 그대로, 예: "카페라떼")과 position(예: "화면 가운데 왼쪽", 짧게 12자 이내)만 정확히 채우고 say는 비워도 돼. 버튼의 그림·색·모양 설명, 군말(굳이, ~하면 좋겠습니다 등)은 절대 쓰지 마.
- seen_items: 지금 화면이 메뉴 목록일 때만, 화면에 보이는 메뉴 이름들(최대 10개). 아니면 생략.
- alternative: question_type이 notfound일 때, [지금까지 화면에서 본 메뉴] 중 어르신 목표와 가장 비슷한 메뉴 이름(없으면 생략).
- fallback_tab: scroll=true일 때, 지금 화면에 보이는 작은 하위 탭·분류(예: '음료', '논커피') 중 목표 메뉴가 있을 법한 것의 이름. 없으면 빈 문자열.
- explore: ③번처럼 '여기에 있을 것 같아서' 눌러 보게 하는 안내일 때만 true.
- bbox: [왼쪽,위,오른쪽,아래] 좌표를 [이미지 크기]에 적힌 가로·세로 '픽셀' 기준으로 써. 버튼(글자 포함)을 딱 맞게 감싸는 가장 작은 네모로, 버튼 주변 빈 곳이나 아래쪽 다른 영역은 넣지 마. 버튼이 없으면 null.
- say는 바로 할 말로 시작해. '저기요', '여보세요', '어르신', '자,' 같은 부르는 말이나 추임새, 인사말로 시작하지 마. (좋은 예: "화면 오른쪽 아래 큰 초록색 버튼을 누르세요.")"""

# 브랜드별 메뉴표(어느 카테고리에 어떤 메뉴가 있는지). AI가 화면에 안 보이는 메뉴의 탭을 추론하는 데 쓰는 참고 자료.
MENU_REF = """[브랜드별 메뉴표 — 참고용 힌트]
아래는 각 브랜드 웹사이트의 메뉴 분류야. 실제 키오스크와 탭 이름이 다를 수 있으니, 화면에 보이는 탭·글자가 항상 우선이야.
화면의 로고·글자로 브랜드를 알아볼 수 있을 때만 그 브랜드 표를 써. 모르면 이 표는 무시해.
쓰는 법: ① 어르신이 말한 메뉴가 어느 대분류/하위 탭에 있을지 추측해서 그 탭을 먼저 안내(화면에 그 탭이 실제로 있을 때만). ② 화면에서 못 찾으면 같은 하위 탭의 비슷한 메뉴를 대안으로 제안. ③ 표에 없는 메뉴를 단정해서 '없다'고 말하지는 마.

■ 투썸플레이스
- 커피/음료 > NEW: 솔티드 카라멜 라떼, 자바칩 프라페, 윈터 뱅쇼, 뱅쇼 로우 슈거
- 커피/음료 > 커피: 아메리카노, 카페 라떼, 솔티드 카라멜 라떼, 블랙 치즈폼 라떼, 바닐라 라떼, 카라멜 마키아또, 카페 모카, 카푸치노, 레몬 커피, 레몬 카페 라떼, 디카페인 밀샷추, 디카페인 민트 밀샷추, 생크림 아메리카노, 생크림 카페 라떼, 생크림 말차 카페 라떼, 바닐라빈 라떼, 콜드브루, 콜드브루 라떼, 바닐라빈 콜드브루 라떼, 디카페인 콜드브루, 디카페인 콜드브루 라떼, 하프 카페인 콜드브루, 하프 카페인 콜드브루 라떼, 피치 아샷추, 레몬 아샷추, 롱 블랙, 숏 라떼, 스페니쉬 연유 라떼, 에스프레소, 오트 화이트 라떼
- 커피/음료 > 음료: 자바칩 프라페, 딸기 요거트 프라페, 딸기 라떼(스트로베리 라떼), 흑임자 라떼, 쑥 라떼, 율무 라떼, 구운 밤 라떼, 자몽톡 망고 프라페, 피나콜라다 프라페, 골든 메달리스트 프라페, 딸기초코 모나카 눈꽃컵, 멜론 주스, 샤인 청포도 주스, 현미 미숫가루, 우리 대추 수정과, 우리 쌀 식혜(ICED ONLY), 민트 초코칩 쉐이크, 로얄 밀크티 쉐이크, 블루베리 요거트 드링크, 초콜릿 라떼, 키위 바나나 주스, 오렌지 자몽 주스, 쿠키 쉐이크, 애플망고 주스, 요거트프라페, 스트로베리 피치프라페, 허니 레몬 에이드, 오렌지에이드, 자몽에이드, 바닐라 밀크 쉐이크
- 커피/음료 > 티/티라떼: 윈터 뱅쇼, 뱅쇼 로우 슈거, 자몽톡 허니 블랙티, 말차(HOT), 아이스 말차, 말차 라떼, 유자 레몬 말차 토닉, 애플망고 말차 라떼, 유자 생강차, 유자 레몬티, 허니 레몬티, 애플 민트티, 오렌지 자몽티, 로얄 밀크티, 그린티 라떼, 피치 아이스티, 레몬 아이스티, ice버블 그린티 라떼, 그나와 민트, 얼그레이, 크림 카라멜, 카모마일
- 커피/음료 > 아이스크림/빙수: 컵)소프트 밀크 아이스크림, 콘)소프트 밀크 아이스크림, 콘)초코탑 밀크 아이스크림, 컵)초코탑 밀크 아이스크림, 모나카 딸기초코 맛
- 홀케이크 > NEW: 크림탑 스초생(크초생), 패딩 베어, 윈터 스노우맨, 스트로베리 썰매, 윈터 레드 베리, 윈터 딥 쇼콜라, 화이트 스노우 생크림, 브라우니 루돌프, 스트로베리 요거트 트리
- 홀케이크 > 홀케이크: 크림탑 스초생(크초생), 스초생®, 화이트 스초생, 두초생 미니(Special Edition), 패딩 베어, 윈터 스노우맨, 스트로베리 썰매, 윈터 레드 베리, 윈터 딥 쇼콜라, 화이트 스노우 생크림, 브라우니 루돌프, 스트로베리 요거트 트리, 바닐라빈 크렘브륄레, 마이투썸초코, 초코 퍼지 케이크, 파베 초콜릿 케이크, 클래식 가토 쇼콜라, 말차 스초생, 생딸기 생크림 케이크, 망고생, 생블루베리 요거트 생크림, 부드러운 고구마 생크림 케이크, 촉촉한 밤 생크림 케이크, 투썸 해피데이 베어, 마이 투썸하트 듀오, 투썸 오벌 티라미수, 뉴욕 치즈, 바스크 치즈 케이크(고르곤졸라), 더 블랙 그뤼에르 치즈(1호), TWG 얼그레이 밀크티 쉬폰, 스초생 프레지에, 스초생2단, 아박® 홀케이크, 말차 아박 홀케이크, 파티팩 초코 크런치 아박, 파티팩 두아박, 파티팩 아박®, 파티팩 스초생, 파티팩 베초생, 파티팩 샤초생, 파티팩 마스카포네 티라미수, 파티팩 말차 초코 크런치 아박
- 디저트 > 피스케이크: 바닐라빈 크렘브륄레(쁘띠), 부드러운 고구마 생크림 케이크(쁘띠), 초코 퍼지 케이크(쁘띠), 파베 초콜릿 케이크(쁘띠), 떠먹는 말차 초코 크런치 아박, 떠먹는 초코 크런치 아박, 떠먹는 아박®, 떠먹는 두아박, P.망고생, 생블루베리 요거트 생크림(쁘띠), 떠먹는 스초생®, 떠먹는 베초생®, 떠먹는 샤초생®, 떠먹는 마스카포네 티라미수, P.생딸기 생크림 케이크, P.생베리 생크림 케이크, P.바스크 치즈 케이크(고르곤졸라), P.바스크 치즈 케이크(말차), P.투썸 레드 벨벳, P.뉴욕 치즈, P.클래식 가토 쇼콜라, P.그뤼에르 치즈 무스, 투썸 브라우니, 생크림 쉬폰, 초코 생크림 쉬폰, 바닐라 크로캉 롱 슈
- 디저트 > 마카롱: 투썸 마카롱 세트(6개입), 투썸 마카롱 세트(12개입), 황치즈 마카롱, 청포도 요거트 마카롱, 마다가스카르 바닐라 마카롱, 초콜릿 마카롱, 산딸기 마카롱, 블루베리 마카롱
- 푸드 > 샌드위치: 불닭 콘치즈 파니니, 햄 에그 토스트, 불고기 치즈 멜트 파니니, 핫치킨 치즈 멜트 파니니, 햄 치즈 에그 샌드위치, 햄 치즈 곡물 샌드위치, 멕시칸 파니니, 페스토 햄 치즈 파니니, 바베큐 치킨 파니니, 트러플 머쉬룸 오믈렛 파니니, 오븐에 구운 몬테크리스토, 에그 함박 브리오슈 번, 부드러운 에그 잉글리쉬 머핀, 베이컨 체다 베이글, 스크램블 에그 샌드위치, 크로크무슈, B.E.L.T 샌드위치, 크랜베리 치킨 샌드위치, 햄치즈&쉬림프 미니번 샌드위치, 감자 샐러드번, 에그 샐러드번
- 푸드 > 샐러드/기타: 치킨 타코 포케 샐러드, 리코타 바질 펜네 샐러드, 멀티 그레인 치킨 샐러드, 플레인 그릭 요거트, 양송이 크림 수프with브리오슈번, 반숙란
- 푸드 > 베이커리: 피자빵(w/불닭 소스), 구운 야채 고로케, 구운 핫치킨 고로케, 버터 스콘, 초코칩 스콘, 블루베리 스콘, 애플 휘낭시에, 생미쉘 시트러스 마들렌, 핑구 롤리팝(깜짝), 핑구 롤리팝(우와), 핑구 롤리팝(눈물), 쿠키 선물 세트(3개입), 아몬드 크랜베리 쿠키, 초콜릿 피칸 사블레, 글루텐 프리 아몬드 코코넛 튀일, 올리브 치즈 베이글, 블루베리 베이글, 소금 프레첼 베이글, 클래식 베이글, 무화과 크림치즈 스프레드, 플레인 크림치즈 스프레드, 순 우유 크림빵, 소금 버터빵, 블루베리 아몬드 크루아상, 코코넛 카야 크루아상, 월넛 초코칩 쿠키, 초코 마카다미아 쿠키, 크랜베리 호두 깜빠뉴
- 푸드 > 스낵: 자일리톨 캔디 배향, 자일리톨 캔디 민트향, 식물성 프로틴바 초코 브라우니, 촉촉한 우리 찐밤, 그릭요거트 그래놀라 바, 고구마 바, 픽업 초코&밀크 비스킷 바, 픽업 초코 비스킷 바, 넛츠 앤 푸르츠

■ 롯데리아(리아)
- 추천메뉴: 무신사 무진장 스모키 더블비프, 무신사무진장 스모키치킨비프, 리아 불고기 레드, 리아 불고기 더블 레드, 리아 두툼새우, 리아 두툼새우 스파이시토마토, 하와이안 모짜렐라버거, 통다리 크리스피치킨버거(그릭랜치), 통다리 크리스피치킨버거(파이어핫), 나폴리 모짜렐라버거 토마토바질, 나폴리 모짜렐라버거 발사믹바질, 전주 비빔라이스 버거, 리아 새우 베이컨, 리아 불고기 베이컨, 더블 클래식치즈버거(버터번), 더블 데리버거, 더블 한우불고기버거, 한우불고기버거, 모짜렐라 인 더 버거 베이컨, 한우연인팩, 한우명품팩
- 버거: 무신사 무진장 스모키 더블비프, 무신사무진장 스모키치킨비프, 리아 불고기 레드, 리아 불고기 더블 레드, 리아 두툼새우, 리아 두툼새우 스파이시토마토, 하와이안 모짜렐라버거, 통다리 크리스피치킨버거(파이어핫), 통다리 크리스피치킨버거(그릭랜치), 나폴리 모짜렐라버거 발사믹바질, 나폴리 모짜렐라버거 토마토바질, 전주 비빔라이스 버거, 리아 새우 베이컨, 리아 불고기 베이컨, 더블 한우불고기버거, 한우불고기버거, 더블 클래식치즈버거(버터번), 더블 치킨버거, 더블 데리버거, 더블엑스투버거, 리아 불고기 더블(빅불), 미라클버거, 더블 미라클버거, 모짜렐라 인 더 버거 베이컨, 핫크리스피치킨버거, 리아 사각새우 더블, 클래식치즈버거(버터번), 리아 불고기, 리아 새우, 치킨버거, 데리버거, 한우연인팩, 한우명품팩
- 디저트: 디지게 매운 돈까스(디진다맛), 디지게 매운 돈까스(양념맛), 양념너겟, 치킨너겟, 포테이토, 포테이토(L), 양념감자, 치즈스틱, 롱치즈스틱, 통오징어링, 지파이 하바네로(L), 지파이 고소한맛(S), 코울슬로
- 치킨: 화이어윙, 치킨휠레, 치킨다리 1조각, 후라이드 순살치킨 (R), 후라이드순살치킨N (R), 후라이드 순살치킨 (L), 후라이드순살치킨N (L), 치킨다리 하프팩(4조각)
- 음료: 콜라, 사이다, 제로슈거콜라, 제로사이다(R), 말차라떼, 아이스티, 레몬에이드, 아메리카노, 아이스 아메리카노, 카페라떼(살균우유), 아이스카페라떼(살균우유), 오렌지주스(PET), 핫초코
- 아이스샷: 팥빙수(보냉백 포함), 팥빙수, 말차빙수(보냉백 포함), 말차빙수, 토네이도 말차쿠키, 토네이도 망고젤리, 토네이도 초코쿠키, 토네이도 스트로베리, 토네이도 더블초코, 선데아이스크림 플레인, 선데아이스크림 스트로베리, 선데 허쉬초코, 소프트콘

■ 버거킹
- 추천메뉴: 해장 와퍼, 오리지널스 브리티쉬 체다 에그, 오리지널스 뉴욕 스테이크, 메종 트러플치즈 버거, 블랙 트러플치즈 버거, 쯔란로제 딥 치즈 크리스퍼, 몬스터 맥시멈2, 트러플 머쉬룸 파이 로얄, 핫초코, 아이스초코
- 오리지널스&맥시멈: 오리지널스 브리티쉬 체다 에그, 오리지널스 뉴욕 스테이크, 몬스터 맥시멈, 몬스터 맥시멈2, 몬스터 맥시멈3, 더오치 맥시멈2
- 프리미엄: 해장 와퍼, 블랙 트러플치즈 버거, 트러플 머쉬룸 와퍼, 핫 트러플 머쉬룸 와퍼, 메종 트러플치즈 버거, 몬스터와퍼, 베이컨치즈와퍼, 콰트로치즈와퍼, 통새우와퍼
- 와퍼&주니어: 와퍼, 치즈와퍼, 불고기와퍼, 갈릭불고기와퍼, 콰트로치즈 와퍼주니어, 통새우와퍼주니어, 더블비프불고기버거, 와퍼주니어, 치즈와퍼주니어, 불고기와퍼주니어, 비프불고기버거, 치즈버거
- 치킨&슈림프: 롱치킨버거, 쯔란로제 크리스퍼, 쯔란로제 딥 치즈 크리스퍼, 더 크리스퍼, 더 크리스퍼 베이컨&치즈, 크리스퍼 랩, 치킨킹BLT, 치킨킹, 통새우슈림프버거, 치킨 치즈 마요 버거, 치킨버거
- 올데이스낵&올데이킹: 롱치킨버거, 불고기 롱치킨버거, 치킨 치즈 마요 버거, 몬스터 주니어, 더블비프불고기버거, 콰트로치즈와퍼주니어, 통새우와퍼주니어, 비프불고기버거, 크리스퍼 텐더, 크리스퍼 랩, 리얼어니언링(R), 애플 파이 로얄, 21치즈스틱, 초코 선데, 밀크 선데, 코카콜라 제로(L), 닥터페퍼 제로(L), 스프라이트 제로(L)
- 모닝: 오믈렛 크루아상위치, 잠봉햄&치즈 크루아상위치, BLT 오믈렛 크루아상위치, 비프 킹 랩, 해쉬브라운
- 사이드: 딥 트러플 프라이, 트러플 머쉬룸 파이 로얄, 비프 킹 랩, 크리스퍼 텐더, 크리스퍼 랩, 바삭킹, 리얼 어니언링(L·R), 너겟킹, 코코넛슈림프, 21치즈스틱, 쉐이킹프라이(매콤치즈·스윗어니언·구운갈릭), 프렌치프라이(R·L), 코울슬로, 콘샐러드, 빅 딥 체다치즈, 소스(스위트칠리·허니머스타드·디아블로), 시즈닝(구운갈릭·스윗어니언·매콤치즈)
- 음료&디저트: 아이스 카페라떼, 카페라떼, 킹플로트(닥터페퍼 제로), 애플 파이 로얄, 밀크 선데, 초코 선데, 아이스 아메리카노, 아메리카노, 닥터페퍼 제로, 코카콜라, 코카콜라 제로, 스프라이트, 스프라이트 제로, 미닛메이드 오렌지, 순수(미네랄워터), 핫초코, 아이스초코

■ 맥도날드
- 버거 > 치킨버거: 더블 맥스파이시 상하이 버거 세트, 맥스파이시 상하이 버거 세트, 맥크리스피 치킨 디럭스 세트, 맥크리스피 치킨 클래식 세트, 맥치킨 모짜렐라 세트, 맥치킨 세트
- 버거 > 버거전체: 크리스마스 트러플 치즈 버거 세트, 크리스마스 핫 트러플 치즈 버거 세트, 빅맥 세트, 더블 맥스파이시 상하이 버거 세트, 맥스파이시 상하이 버거 세트, 1955 버거 세트
- 맥런치 > 맥런치 세트: 크리스마스 트러플 치즈 버거 세트, 크리스마스 핫 트러플 치즈 버거 세트, 빅맥 세트, 맥스파이시 상하이 버거 세트, 1955 버거 세트, 맥크리스피 치킨 디럭스 세트, 베이컨 토마토 디럭스 세트, 토마토 치즈 비프 버거 세트, 더블 불고기 버거 세트
- 맥모닝 > 맥머핀: 크리스마스 트러플 치즈 머핀 세트, 그릴드 치킨 모닝 버거 콤보, 그릴드 치킨 모닝 버거 세트, 더블 그릴드 치킨 모닝 버거 콤보, 더블 그릴드 치킨 모닝 버거 세트, 베이컨 토마토 에그 머핀 세트, 에그 맥머핀 세트, 베이컨 에그 맥머핀 세트, 소시지 에그 맥머핀 콤보, 소시지 에그 맥머핀 세트, 치킨 치즈 머핀 세트, 상하이 치킨 스낵랩
- 맥모닝 > 핫케익: 핫케익 2조각, 핫케익 3조각 세트
- 맥모닝 > 디럭스 브렉퍼스트: 디럭스 브렉퍼스트 세트
- 사이드&디저트 > 사이드 메뉴: 트러플 시즈닝 후렌치 후라이, 트러플 시즈닝 맥쉐이커, 치킨 모짜렐라 스낵랩, 홍천 우리쌀 칩, 맥윙 2조각, 맥윙 4조각, 맥윙 8조각, 맥윙 2조각 콤보, 맥윙 4조각 콤보, 맥너겟 4조각, 맥너겟 6조각, 골든 모짜렐라 치즈스틱 2조각, 골든 모짜렐라 치즈스틱 4조각, 후렌치 후라이, 상하이 치킨 스낵랩, 맥스파이시 치킨 텐더, 해쉬 브라운, 코울슬로
- 사이드&디저트 > 디저트 메뉴: 애플 파이, 오레오 맥플러리, 딸기 오레오 맥플러리, 초코 오레오 맥플러리, 베리 스트로베리 맥플러리, 스트로베리콘, 아이스크림콘, 초코 선데이 아이스크림, 딸기 선데이 아이스크림, 바닐라 선데이 아이스크림
- 맥카페&음료 > 맥카페&음료 전체메뉴: 아메리카노, 디카페인 아메리카노, 아이스 아메리카노, 디카페인 아이스 아메리카노, 카페라떼, 디카페인 카페라떼, 아이스 카페라떼, 디카페인 아이스 카페라떼, 바닐라 라떼, 디카페인 바닐라 라떼, 아이스 바닐라 라떼, 디카페인 아이스 바닐라 라떼, 카푸치노, 디카페인 카푸치노, 드립 커피, 아이스 드립 커피, 코카-콜라, 코카-콜라 제로, 스프라이트, 스프라이트 제로, 환타, 피치 아이스티, 바닐라 쉐이크, 딸기 쉐이크, 초코 쉐이크, 오렌지 주스, 생수
- 해피밀 > 해피밀 전체메뉴: 홍천 우리쌀 칩, 베이컨 에그 맥머핀, 에그 맥머핀, 소시지 에그 맥머핀, 핫케익 2조각, 해쉬 브라운, 후룻볼 파인애플, 생수, 오렌지 주스, 불고기 버거, 햄버거, 치즈버거, 맥너겟 4조각, 후렌치 후라이, 골든 모짜렐라 치즈스틱 2조각
- 해피 스낵 > 해피 스낵: 애플 파이, 치킨 모짜렐라 스낵랩, 불고기 버거, 아이스 드립 커피, 맥너겟 4조각, 스프라이트 제로

■ KFC
- 추천메뉴: 핫윙버켓(6조각), 켚와플통다리디핑팩, 징거와플샌드더블팩, 징거와플샌드빅박스, 켚와플브런치세트, 둠트리플다운, 둠징거박스, 둠로디드스낵, 둠타르트박스, 둠징거슈퍼박스, 둠쉐이킹버켓, 둠징거인피니티팩, 둠패밀리팩, 둠프라이, 믹스드스낵, 믹스드텐더, 믹스드통다리, LateNight 슈퍼딜, LateNight 치킨딜, LateNight 징거딜
- 치킨&세트: 갓쏘이통다리, 갓쏘이치킨, 핫크리스피통다리, 오리지널통다리, 해쉬통다리세트, 갓양념 통다리, 갓양념 치킨, 오리지널 치킨, 핫크리스피 치킨, 둠쉐이킹버켓, 핫윙, LateNight 치킨딜, 핫크리스피와플치킨콤보, 믹스드스낵, 텐더, 핫윙버켓(6조각), 핫크리스피와플치킨, 믹스드텐더, 믹스드통다리
- 버거&세트: 둠패밀리팩, LateNight 슈퍼딜, 켚와플통다리디핑팩, 둠징거인피니티팩, 둠트리플다운박스, 징거와플샌드더블팩, 둠트리플다운세트, 둠징거슈퍼박스, 징거와플샌드빅박스, 징거더블다운박스, LateNight 징거딜, 둠징거박스, 둠트리플다운, 칰폴레맵징거타워박스, 치즈징거통다리박스, 징거BLT박스, 징거타워박스, 칰폴레맵징거통다리박스, 징거더블다운세트, 클래식징거통다리박스, 둠징거세트, 징거박스, 징거와플샌드세트, 해쉬와플샌드브런치박스, 칰폴레맵징거타워세트, 치즈징거통다리세트, 징거BLT세트, 징거타워세트, 칰폴레맵징거통다리세트, 징거더블다운, 징거와플샌드콤보, 클래식징거통다리세트, 둠징거, 징거세트, 징거와플샌드, 툼켄치밥세트, 갓양념켄치밥세트, 툼켄치밥콤보, 칰폴레맵징거타워, 치즈징거통다리, 징거BLT, 켚와플브런치세트, 징거타워, 칰폴레맵징거통다리, 트위스터세트, 클래식징거통다리, 해쉬와플샌드콤보, 갓양념켄치밥콤보, 징거, 툼켄치밥, 해쉬와플샌드, 갓양념켄치밥, 트위스터, 버터갈릭라이스
- 스낵&사이드: 둠타르트박스, 둠로디드스낵, 둠너겟, 너겟, 둠프라이, 매쉬포테이토 그레이비, 프렌치프라이, 버터비스켓, 둠에그타르트, 에그타르트, 코울슬로, 해쉬브라운, 켚와플, 빅그레이비, 커넬오리지널시즈닝, 트러플치르르시즈닝, 리치메이플, 갓양념소스, 그레이비소스, 스모키머스타드소스, 스위트칠리소스, 스파이시마요소스, 파이어칠리소스, 살사댄스, 딸기잼
- 음료: 페트콜라500mL, 코카콜라, 코크제로, 아이스아메리카노, 닥터페퍼제로, 스프라이트, 스프라이트제로, 아메리카노, 환타오렌지, 캔콜라245mL, 아이스초코, 핫초코, 오렌지주스, 생수
"""
# 브랜드별 주문 흐름·버튼 위치·색(영상에서 정리). AI가 지금 화면이 흐름의 어디쯤인지 보고 다음 버튼을 안내하는 데 쓰는 참고 자료.
FLOW_REF = """[브랜드별 주문 흐름·버튼 위치 — 참고용 힌트]
영상으로 본 일반적인 흐름이야. 매장·기기 버전마다 이름·색·위치가 다를 수 있으니 화면에 실제로 보이는 것이 항상 먼저야. 브랜드를 확실히 알아볼 때만 써. 어르신이 "다음에 뭐 눌러요?", "어디서 찾아요?" 할 때 지금 화면이 흐름의 어디쯤인지 짐작해 다음 버튼을 안내하는 데 써.
원두·영수증·쿠폰 같은 건 이 표에 있어도 어르신께 먼저 묻거나 말하지 마.

■ 투썸플레이스
- 흐름: 대기 화면 아무 데나 터치 → 매장/포장 창(흰 카드 두 개, 왼쪽 매장·오른쪽 포장) → 메뉴판 → 메뉴 카드 터치 → 옵션 창(1 온도 핫/아이스, 2 사이즈 레귤러/라지, 3 원두, 4 포장·일회용컵) → 맨 아래 오른쪽 진한 빨강 '담기' → 오른쪽 주문내역 → 오른쪽 아래 빨강 '결제하기'(그 아래 '처음으로') → 주문내역 재확인에서 또 '결제하기' → 적립 창(왼쪽 '건너뛰기', 오른쪽 '확인') → 결제방법(신용카드·모바일쿠폰·투썸기프트카드·간편결제·바코드할인, 아래 '취소') → 카드 투입 → 픽업.
- 탭: 윗줄 가로(커피&음료·델리·케이크·빵·MD), 그 아래 줄 가로(에스프레소 베리에이션·음료·티 베리에이션·병음료). 선택된 탭은 진한 빨강.
- 탭 대응: 커피 이름 메뉴 → 에스프레소 베리에이션, 프라페·쉐이크·주스·에이드·과일·곡물류 음료와 흑임자·쑥 같은 라떼 → 음료, 차·밀크티·아이스티·말차 → 티 베리에이션, 병에 든 음료 → 병음료.
- 포장을 고르면 일회용컵이 자동 선택돼. 사이즈 이름은 화면에 적힌 대로(레귤러/라지) 말해.

■ 롯데리아
- 흐름: 매장 식사/포장 주문(가운데 큰 버튼 두 개) → 메뉴 선택 → 버거 터치 → 세트 선택(버거만/세트, 필수) → 세트면 디저트·음료 고르기 → '주문 담기' → 하단 오른쪽 붉은·주황 '결제' → 주문 내역 확인 → 결제 수단(신용카드·현금) → 카드 투입 → 포인트 적립 화면(예/아니오) → 영수증 → 번호 호출.
- 탭: 화면 왼쪽에 세로로(추천 메뉴·버거·디저트 및 치킨·음료 및 커피, 시간대에 따라 런치 메뉴). 선택된 탭은 주황·붉은색.
- 화면 맨 아래 보조 버튼 줄: 처음으로·작은도움·화면확대·낮은화면·고대비·음성안내. 글씨가 작거나 높아서 안 보이면 '화면확대'나 '낮은화면'을 안내할 수 있어.

■ KFC
- 흐름: 화면 터치 → 매장 식사/포장 주문 → 메뉴 선택 → 버거 터치 → 단품/세트/박스 선택 → (필요하면 추가·사이드 변경·음료 변경, 없으면 '다음') → 하단 '주문하기' → 추가 주문 여부에서 '다음' → 주문 리스트 확인 후 '결제' → 결제 방법(신용 체크 카드·삼성페이·KFC 선불 카드·간편결제) → 카드 투입 → 적립(번호 입력 후 승인, 안 하면 취소) → 주문번호.
- 탭: 화면 위쪽 2줄 가로. 윗줄 KFC 베스트 메뉴·박스·버켓·버거·치킨, 아랫줄 순살 치킨·사이드·음료·주류. 선택된 탭은 파란 테두리.
- 오른쪽 위: HOME·사용안내·영양정보·Language. 하단: 쿠폰사용·전체취소·주문하기.
- 카드 투입구는 정면 오른쪽 아래, 영수증은 왼쪽 아래.

■ 맥도날드
- 흐름: 대기 화면 하단의 '주문하기' → 매장/포장(가운데 흰 카드 두 개) → 메뉴 → 버거 터치 → 세트 선택/단품 선택 → 세트면 사이즈(기본/라지) → 사이드 → 케첩 여부 → 음료 → 추가제품(건너뛰기 가능) → 메뉴 요약에서 '장바구니에 담기'(노란색) → 오른쪽 아래 노란 '결제하기' → 추천 메뉴에서 '선택안함' → 주문 내역 확인 후 노란 '주문 완료' → 수령 방식(테이블 서비스/카운터에서 픽업) → 결제 수단(포인트 적립·카드 결제·간편결제) → 카드 투입 → 주문번호.
- 탭: 화면 왼쪽에 세로로(추천메뉴·맥런치·이달의 해피스낵·버거&세트·버거·커피&디저트·해피밀 등). 선택된 탭은 노란색. 영상마다 이름이 조금 달라.
- 진행 버튼은 대부분 하단의 노란색.

■ 버거킹
- 흐름: 시작 화면 아무 데나 터치 → 비회원으로 주문(왼쪽 노란색)/멤버십 번호 입력(오른쪽 빨강) → 메인 메뉴 → 버거 카드 터치 → 구성 선택 팝업(라지세트/세트/단품, 빨간 '확인') → 세트면 사이드 → '완료' → 음료 → '완료' → 세트 요약에서 '카트담기'(진한 갈색) → 오른쪽 아래 빨간 '결제하기' → 추가 메뉴 팝업에서 '아니오' → 매장식사/포장주문(흰 카드) 고르고 '확인' → 주문 확인에서 빨간 '결제' → 신용카드 등 결제수단 → 카드 투입 → 멤버십 적립 화면에서 '적립 없이 주문완료' → 주문번호.
- 탭: 영상에 따라 화면 왼쪽 세로(추천메뉴·스페셜&할인팩·프리미엄·와퍼&주니어·치킨&슈림프버거·사이드·음료&디저트) 또는 위쪽 가로(스페셜팩·신제품·프리미엄·와퍼&주니어 …).
- 진행 버튼은 대부분 빨간색, '취소'는 어두운 갈색·회색.
"""
# 분석 AI 지침 최종 완성: 기본 지침 + 메뉴표 + 흐름표.
SYSTEM = SYSTEM + "\n\n" + MENU_REF + "\n\n" + FLOW_REF



# 버튼 이름을 비교하기 쉽게 공백·괄호·기호를 없애고 소문자로 만듦.
def _norm(t):
    return re.sub(r"[\s()\[\]·.,'\"]", "", str(t or "")).lower()


# ---- 메뉴표 검색: 어르신이 찾는 메뉴가 메뉴표 어느 분류에 있는지 코드로 먼저 찾아서 AI에게 힌트로 줌 ----
# (긴 메뉴표를 AI가 훑다가 놓치는 일을 줄이려고). 표에 같은 이름이 있으면 그 분류를, 없으면 이름이 가장 비슷한 메뉴의 분류를 알려 줌.
def _menu_rows():
    brand, rows = None, []
    for ln in MENU_REF.split("\n"):
        if ln.startswith("■"):
            brand = ln[1:].strip()
            continue
        m = re.match(r"^- (.+?): (.+)$", ln)
        if m and brand:
            for it in m.group(2).split(","):
                if it.strip():
                    rows.append((brand, m.group(1).strip(), it.strip()))
    return rows


def _grams(t):
    n = _norm(t)
    return {n[i:i + 2] for i in range(len(n) - 1)}


_ROWS = _menu_rows()
_DF = {}
for _b, _c, _i in _ROWS:
    for _g in _grams(_i):
        _DF[_g] = _DF.get(_g, 0) + 1


def _tabs_note(c):
    """분류 'A > B'를 '큰 탭 A 안의 하위 탭 B'로 풀어 설명(큰 탭이 이미 선택됐으면 하위 탭을 누르게)."""
    if " > " not in c:
        return ""
    top, sub = [x.strip() for x in c.split(" > ", 1)]
    if _norm(top) == _norm(sub):
        return ""
    return f" ※ '{top}'은 위쪽 큰 탭, '{sub}'는 그 아래 줄의 하위 탭이야. 큰 탭이 이미 선택돼(빨간색) 있으면 큰 탭은 누르지 말고 하위 탭 '{sub}'만 눌러."


def menu_hint(goal):
    """goal(찾는 메뉴 이름)에 대한 메뉴표 검색 결과 글. 못 찾거나 글이 너무 길면 빈 글."""
    import math
    gn = _norm(goal)
    if not (2 <= len(gn) <= 20):
        return ""
    exact = [(b, c, i) for b, c, i in _ROWS if _norm(i) == gn or (len(gn) >= 3 and gn in _norm(i))]
    if exact:
        seen_bc, uniq = set(), []
        for b, c, i in exact:                 # 같은 분류는 한 번만
            if (b, c) not in seen_bc:
                seen_bc.add((b, c)); uniq.append((b, c, i))
        txt = " / ".join(f"{b} · {c}에 '{i}'" for b, c, i in uniq[:3])
        txt += _tabs_note(uniq[0][1])
        return (f"[메뉴표 검색] '{goal}': 메뉴표에 있어 → {txt}. 화면에 보이는 브랜드의 것만 참고해. "
                "그 분류(탭)가 지금 선택된 탭이 아니면 스크롤하지 말고 그 탭부터 눌러.")
    gg, n = _grams(goal), len(_ROWS)
    sc = {}
    for b, c, i in _ROWS:
        v = sum(math.log(n / (1 + _DF[g])) for g in gg & _grams(i))
        if v > 0:
            sc.setdefault((b, c), []).append((v, i))
    best = []
    for k, v in sc.items():
        v.sort(reverse=True)
        best.append((v[0][0] + 0.3 * sum(x[0] for x in v[1:3]), k, [x[1] for x in v[:2]]))
    best.sort(reverse=True)
    if not best:
        return ""
    txt = " / ".join(f"{b} · {c} ({', '.join(its)})" for _, (b, c), its in best[:3])
    txt += _tabs_note(best[0][1][1])
    return (f"[메뉴표 검색] '{goal}': 같은 이름은 메뉴표에 없음. 이름이 비슷한 메뉴가 있는 분류 → {txt}. "
            "화면에 보이는 브랜드의 것만 참고하고, 그 분류의 탭이 지금 선택된 탭이 아니면 스크롤하지 말고 그 탭부터 눌러 보게 해(확신이 중간이면 '있을 것 같아요'라고).")


# AI 응답에서 누를 버튼의 위치(박스)를 고름. 이름과 위치가 한 쌍인 항목을 우선해 엉뚱한 자리에 박스를 치는 실수를 줄임.
def pick_bbox(res, with_pair=False):
    """AI가 적은 '버튼 목록'(label+bbox) 중에서 누를 버튼과 이름이 같은 항목의 박스를 우선 사용.
    이름과 위치가 한 항목으로 묶여 있어서 '포장'이라 해놓고 '매장' 자리에 박스를 치는 실수를 줄임."""
    label = _norm(res.get("button_label"))
    best, paired = None, False
    if label:
        for b in (res.get("buttons") or []):
            if not isinstance(b, dict):
                continue
            nb = _norm(b.get("label"))
            if nb and (nb == label or nb in label or label in nb):
                bb = valid_bbox(b.get("bbox"))
                if bb is not None:
                    best, paired = bb, True
                    if nb == label:
                        break
    out = best if best is not None else valid_bbox(res.get("bbox"))
    return (out, paired) if with_pair else out


# '아이스, 라지'처럼 버튼 이름이 둘인데 버튼 목록(buttons)에 각각의 이름과 위치가 있으면 그 둘을 한꺼번에 돌려줌(박스 두 개용).
def multi_targets(res):
    if not res.get("found") or res.get("question") or res.get("scroll"):
        return []
    lab = _norm(res.get("button_label"))
    if not lab:
        return []
    out, seen = [], set()
    for b in (res.get("buttons") or []):
        if not isinstance(b, dict):
            continue
        nb, bb = _norm(b.get("label")), valid_bbox(b.get("bbox"))
        if nb and len(nb) >= 2 and bb is not None and nb in lab and nb != lab and nb not in seen:
            out.append((str(b.get("label")).strip(), bb))
            seen.add(nb)
    if len(out) >= 2 and sum(len(_norm(n)) for n, _ in out[:2]) >= len(lab) - 3:
        return out[:2]
    return []


# 단어 끝 받침 유무에 따라 을/를, 은/는 같은 조사를 골라 줌.
def josa(word, with_final, without_final):
    """받침이 있으면 with_final(을/은), 없으면 without_final(를/는)."""
    ch = (word or "").strip()[-1:]
    if "가" <= ch <= "힣":
        return with_final if (ord(ch) - 0xAC00) % 28 else without_final
    return without_final


# 질문 종류(매장/포장, 온도, 사이즈 …)별로 정해진 질문 문장과 선택지 틀. 말투가 흔들리지 않게 고정.
QTEMPL = {   # 질문 종류별로 정해진 문장과 선택지 (None이면 AI가 화면에서 읽은 선택지를 씀)
    "dine_in_takeout": ("여기서 드실래요, 포장해 가실래요?", ["여기서 먹어요", "포장할게요"]),
    "temperature": ("따뜻하게 드실래요, 차갑게 드실래요?", ["따뜻하게", "차갑게"]),
    "goal": ("무엇을 드시고 싶으세요?", None),
    "size": ("크기는 어떤 걸로 할까요?", None),
    "quantity": ("몇 개 드릴까요?", None),
    "point": ("적립하시겠어요?", ["적립할래요", "안 할래요"]),
    "paynext": ("말씀하신 메뉴는 이미 담겨 있어요. 결제하러 갈까요?", ["결제할래요", "더 담을래요"]),
}


# AI 응답으로 어르신에게 보여 줄 질문 문장을 만듦(정해진 틀 우선).
def question_text(res):
    """질문 문장과 선택지를 돌려줌. 흔한 질문은 정해진 문장을 쓰고, 나머지만 AI가 쓴 짧은 문장을 씀."""
    qt = str(res.get("question_type") or "").strip()
    ai_replies = [str(x) for x in (res.get("quick_replies") or [])]
    if qt in QTEMPL:
        text, fixed = QTEMPL[qt]
        return text, (fixed if fixed is not None else ai_replies)
    if qt == "notfound":
        tg = str(res.get("target") or "").strip() or "찾으시는 메뉴"
        alt = str(res.get("alternative") or "").strip()
        if alt:
            return (f"'{tg}'{josa(tg, '은', '는')} 못 찾았어요. 대신 '{alt}'{josa(alt, '이', '가')} 있었어요.",
                    ["그걸로 할게요", "다른 걸 찾아볼래요", "직원에게 물어볼래요"])
        return (f"'{tg}'{josa(tg, '은', '는')} 못 찾았어요. 어떻게 할까요?", ["다른 걸 찾아볼래요", "직원에게 물어볼래요"])
    if qt == "menu":
        cat = str(res.get("category") or "").strip() or "메뉴"
        return f"잘 찾았어요! 어떤 {cat}{josa(cat, '을', '를')} 드시고 싶으세요?", ai_replies
    return clean_say(res.get("say")) or "어떻게 할까요?", ai_replies


# '○○ 버튼을 누르세요' 같은 정해진 쉬운 안내 문장을 만듦.
def press_text(res):
    """'누르세요' 안내 문장 조립: (짧은 위치 +) 버튼 이름만. 그림·색·모양 설명은 하지 않음."""
    label = str(res.get("button_label") or "").strip()
    pos = str(res.get("position") or "").strip()
    target = str(res.get("target") or "").strip()
    if not label:
        return clean_say(res.get("say"))
    if len(pos) > 16:      # 위치 설명이 길어지면 빼고 버튼 이름만
        pos = ""
    t = f"{pos}에 있는 '{label}' 버튼을 누르세요." if pos else f"'{label}' 버튼을 누르세요."
    if res.get("qty_note"):
        t += " " + res["qty_note"]
    also = res.get("also_labels") or []
    if also:
        t += " 그다음 " + ", ".join(f"'{a}'" for a in also) + "도 눌러 주세요."
    if res.get("explore") and target:
        t += f" 눌러서 '{target}'{josa(target, '을', '를')} 찾아보세요."
    return t


# 메뉴가 안 보여 화면을 내리거나 다른 곳을 찾아야 할 때의 안내 문장을 만듦.
def scroll_text(res):
    target = str(res.get("target") or "").strip()
    fb = str(res.get("fallback_tab") or "").strip()
    t = (f"메뉴를 아래로 밀면서 '{target}'{josa(target, '을', '를')} 찾아보세요." if target
         else "메뉴를 아래로 밀면서 찾아보세요.")
    t += " 찾았다면 그 버튼을 눌러 보세요."
    if fb:
        t += f" 없으면 '{fb}' 버튼을 눌러서 아래로 찾아보세요."
    return t


# '이전·뒤로·취소' 같은 되돌리기 버튼 이름 목록(어르신이 바꾸겠다고 하지 않으면 먼저 누르라고 하지 않음).
BACK_WORDS = ("이전", "뒤로", "취소", "처음으로", "돌아가")
# 선택지 중 '아무거나·모르겠어요' 같은 건너뛰기 답 목록.
SKIP_REPLIES = {"다른거", "아무거나", "기타", "그외", "다른것", "없음", "잘모르겠어요", "모르겠어요", "잘모르겠음"}


# ======================= 길벗 캐릭터 =======================
# 길벗 캐릭터 이미지 경로(없으면 아래 함수가 그려서 만듦).
CHAR_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gilbeot.png")


# 길벗 캐릭터 이미지를 코드로 직접 그려서 파일로 저장(PIL).
def make_character(path):
    """길벗: 둥글고 따뜻한 얼굴 + 길 표지 화살표가 달린 모자. 직접 그린 원본 캐릭터."""
    from PIL import ImageDraw
    k, S = 4, 512
    im = Image.new("RGBA", (S * k, S * k), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)

    def C(cx, cy, r, fill, outline=None, w=0):
        d.ellipse([(cx - r) * k, (cy - r) * k, (cx + r) * k, (cy + r) * k], fill=fill, outline=outline, width=w * k)

    C(256, 290, 200, (255, 201, 77, 255), (240, 160, 40, 255), 8)           # 얼굴
    d.pieslice([70 * k, 40 * k, 442 * k, 330 * k], 180, 360, fill=(242, 140, 40, 255))   # 모자
    d.rounded_rectangle([60 * k, 160 * k, 452 * k, 192 * k], 14 * k, fill=(214, 110, 20, 255))  # 모자 챙
    d.polygon([(256 * k, 70 * k), (306 * k, 118 * k), (276 * k, 118 * k), (276 * k, 150 * k),
               (236 * k, 150 * k), (236 * k, 118 * k), (206 * k, 118 * k)], fill=(255, 255, 255, 255))  # 화살표
    for cx in (190, 322):                                                      # 눈
        C(cx, 265, 26, (60, 40, 30, 255))
        C(cx + 8, 256, 9, (255, 255, 255, 255))
    for cx in (140, 372):                                                      # 볼
        C(cx, 325, 30, (255, 150, 140, 150))
    d.arc([186 * k, 270 * k, 326 * k, 380 * k], 20, 160, fill=(120, 60, 40, 255), width=10 * k)   # 웃는 입
    im = im.resize((S, S), Image.LANCZOS)
    im.save(path)


# 캐릭터 이미지 경로를 돌려줌(없으면 만들고).
def character_path():
    try:
        if not os.path.exists(CHAR_PATH):
            make_character(CHAR_PATH)
        return CHAR_PATH
    except Exception:
        return None


# 말풍선에 쓸 길벗 얼굴 이미지(없으면 🧡 이모지).
def avatar():
    return character_path() or "🧡"


# ======================= 공통 함수 =======================
# AI 말 앞에 붙는 군더더기('저기요', '어르신' 등)를 지우기 위한 패턴.
_LEAD = re.compile(r"^\s*(?:(?:저기요|저기|여기요|여보세요|어르신|할머니|할아버지|선생님|자|그럼|네|아)(?:\s*[,.!~]+\s*|\s+|$))+")


# AI가 한 말에서 군더더기(호칭·인사)를 지워 짧게 정리.
def clean_say(t):
    """AI 말 앞에 붙는 '저기요', '어르신' 같은 부르는 말/추임새를 지움."""
    t = (t or "").strip()
    c = _LEAD.sub("", t).strip()
    return c if len(c) >= 2 else t

# 사진과 함께 AI에게 보낼 '지금까지의 상황' 글을 만듦(주문 현황, 대화 기록, 탐색 횟수, 이번 사건 등).
def build_context(order, history, steps, event, with_frame, explore_n=0, scroll_n=0, seen=None, img_size=None):
    hint = menu_hint(order) if order else ""
    recent = "\n".join(("도우미: " if w == "ai" else "어르신: ") + t for w, t in history[-12:])
    return (
        f"[현재 단계] {'guide' if with_frame else 'chat'}\n"
        f"[지금까지 파악한 주문] {order or '(아직 없음)'}\n"
        f"[최근 대화]\n{recent or '(없음)'}\n"
        f"[이미 안내한 단계] {' → '.join(steps[-6:]) or '(없음)'}\n"
        f"[탐색 횟수] {explore_n}\n"
        f"[지금 분류에서 이미 스크롤 안내한 횟수] {scroll_n}\n"
        f"[지금까지 화면에서 본 메뉴] {', '.join((seen or [])[-30:]) or '(없음)'}\n"
        + (f"[이미지 크기] 가로 {img_size[0]}px, 세로 {img_size[1]}px (좌표는 이 픽셀 기준)\n" if img_size else "")
        + (hint + "\n" if hint else "")
        + f"[이번 상황] {event}"
    )


# AI 답변에서 JSON을 꺼냄. 답이 길이 한도에 걸려 잘렸으면 오류를 내서 알림.
def parse_json(text, stop_reason=None):
    """AI 답변에서 JSON을 꺼냄. 실패하면 받은 내용을 그대로 보여 주는 에러를 냄."""
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    if stop_reason == "max_tokens":
        raise ValueError("AI 답변이 중간에 잘렸어요. 받은 내용:\n" + text[:800])
    start = t.find("{")
    if start == -1:
        raise ValueError("AI 답변에 JSON이 없어요. 받은 내용:\n" + text[:800])
    try:
        obj, _ = json.JSONDecoder().raw_decode(t[start:])
    except json.JSONDecodeError:
        raise ValueError("AI 답변을 읽지 못했어요. 받은 내용:\n" + text[:800])
    if not isinstance(obj, dict):
        raise ValueError("AI 답변 형식이 달라요. 받은 내용:\n" + text[:800])
    return obj


# AI가 준 픽셀 좌표를 0~1000 기준 상대 좌표로 바꿈(사진 크기와 상관없이 쓰려고).
def px_to_norm(res, w, h):
    """AI가 이미지 픽셀 좌표로 적은 bbox들을 앱 내부 기준(0~1000)으로 바꿈."""
    def conv(b):
        if not isinstance(b, (list, tuple)) or len(b) != 4:
            return b
        try:
            x1, y1, x2, y2 = [float(v) for v in b]
        except (TypeError, ValueError):
            return b
        return [x1 / w * 1000, y1 / h * 1000, x2 / w * 1000, y2 / h * 1000]
    if res.get("bbox") is not None:
        res["bbox"] = conv(res["bbox"])
    for b in (res.get("buttons") or []):
        if isinstance(b, dict) and b.get("bbox") is not None:
            b["bbox"] = conv(b["bbox"])
    return res


# 박스 좌표가 말이 되는지(순서, 범위, 너무 작거나 큰 것) 확인하고 정리. 이상하면 None.
def valid_bbox(b):
    if not isinstance(b, (list, tuple)) or len(b) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(v) for v in b]
    except (TypeError, ValueError):
        return None
    cl = lambda v: max(0.0, min(1000.0, v))
    x1, x2, y1, y2 = cl(x1), cl(x2), cl(y1), cl(y2)
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    if x2 - x1 < 15 or y2 - y1 < 15:
        return None
    return [x1, y1, x2, y2]


# (현재 사용 안 함) 예전 자동 인식 때 화면 변화를 재던 축소 이미지 만들기.
def small_frame(img):
    gray = img.mean(axis=2)
    h, w = gray.shape
    bh, bw = h // 24, w // 32
    if bh < 1 or bw < 1:
        return None
    return gray[: bh * 24, : bw * 32].reshape(24, bh, 32, bw).mean(axis=(1, 3)).astype(np.float32)


# (현재 사용 안 함) 예전 자동 인식 때 두 장의 차이를 재던 함수.
def frame_diff(a, b):
    if a is None or b is None:
        return 999.0
    return float(np.abs(a - b).mean())


# 이미지 위에 속이 빈 사각형 테두리를 직접 그림(두께 t, 색 color).
def draw_rect(img, x1, y1, x2, y2, t, color):
    h, w = img.shape[:2]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    img[y1:min(y1 + t, y2), x1:x2] = color
    img[max(y2 - t, y1):y2, x1:x2] = color
    img[y1:y2, x1:min(x1 + t, x2)] = color
    img[y1:y2, max(x2 - t, x1):x2] = color


# 버튼과 주변 30%를 잘라 크게 키우고 빨간 테두리를 그린 '확대 사진'을 만듦.
def make_zoom(img_bgr, bbox):
    """버튼 + 주변 30%를 잘라 크게 만들고 빨간 테두리를 그림. (PIL 이미지 반환)"""
    pil = Image.fromarray(np.ascontiguousarray(img_bgr[:, :, ::-1]))
    W, H = pil.size
    x1, y1, x2, y2 = bbox[0] / 1000 * W, bbox[1] / 1000 * H, bbox[2] / 1000 * W, bbox[3] / 1000 * H
    px, py = (x2 - x1) * 0.3, (y2 - y1) * 0.3
    cx1, cy1, cx2, cy2 = max(0, x1 - px), max(0, y1 - py), min(W, x2 + px), min(H, y2 + py)
    crop = pil.crop((int(cx1), int(cy1), int(cx2), int(cy2)))
    k = 900 / crop.size[0]
    crop = crop.resize((900, max(1, int(crop.size[1] * k))), Image.LANCZOS)
    d = ImageDraw.Draw(crop)
    d.rectangle([(x1 - cx1) * k, (y1 - cy1) * k, (x2 - cx1) * k, (y2 - cy1) * k],
                outline="red", width=max(8, 900 // 50))
    return crop


# ======================= 실시간 카메라 처리 =======================
# 사진 한 장을 분석해 결과 카드·질문·빨간 네모·확대 사진·음성 문장을 만드는 핵심 클래스.
# AI 호출(_call_ai) → 위치 재확인(_refine) → 결과 정리(_handle) 순서로 일함.
class KioskProcessor:
    """사진 한 장을 AI에게 보내 안내/질문 결과(card, bbox, zoom, replies)를 만든다. (화면 UI는 아래 함수들이 담당)"""

    # 처음 상태 만들기: 대화 기록, 주문 현황, 결과 카드, 박스·확대 사진, 잠금(lock) 등.
    def __init__(self):
        self.lock = threading.RLock()
        self.api_key, self.model, self.min_conf = "", "claude-sonnet-5-5", 0.5
        self.order, self.history, self.steps = "", [], []
        self.busy = self.pending_q = self.paused = self.done = False
        self.stale = self.need_retry = False
        self.errs = self.calls = self.explore_n = 0
        self.bbox = None
        self.card = {"kind": "wait", "title": "📷 키오스크 화면을 찍어 주세요", "sub": "길벗이 알려 드릴게요"}
        self.replies, self.outbox = [], []
        self.say, self.say_ver = "", 0
        self.screen, self.allow_back = "", False
        self.q_free = True      # 질문에 입력창/🎤를 같이 보여줄지
        self.scroll_n = 0
        self.t_main = self.t_verify = 0.0
        self.seen = []
        self.q_type = ""
        self.verify_model = "claude-haiku-5-5"   # 박스 위치 다듬기용: 작고 빠른 모델
        self.zoom, self.raw, self.error = None, "", ""

    # API 키·모델·최소 확신도를 설정.
    def configure(self, api_key, model, min_conf):
        self.api_key, self.model, self.min_conf = api_key, model, min_conf

    # 화면 그리기용으로 현재 결과를 한 번에 복사해 줌(잠금을 걸고 안전하게).
    def snapshot(self):
        with self.lock:
            s = dict(card=dict(self.card), replies=list(self.replies), pending_q=self.pending_q,
                     zoom=self.zoom, outbox=list(self.outbox), say=self.say, say_ver=self.say_ver,
                     error=self.error, calls=self.calls, errs=self.errs, raw=self.raw,
                     order=self.order, busy=self.busy, screen=self.screen)
            self.outbox.clear()
        return s

    # 결과 카드(종류, 제목, 설명)를 바꿈. 종류: ok/ask/warn/done 등.
    def _card(self, kind, title, sub=""):
        self.card = {"kind": kind, "title": title, "sub": sub}

    # 길벗이 한 말을 기록 → AI가 자기가 한 말을 기억하고 대화 기록에도 남음.
    def _log(self, say):
        """길벗이 한 말을 기록 → AI가 자기가 한 말을 기억하고, 대화 기록에도 남음."""
        if say:
            self.history.append(("ai", say))
            self.outbox.append(("ai", say))

    # 음성으로 읽을 문장을 지정(같은 문장이면 다시 읽지 않음).
    def _speak(self, text):
        if text and text != self.say:
            self.say = text
            self.say_ver += 1

    # 사진과 상황 글을 AI에 보내 JSON 답(화면 종류, 누를 버튼, 박스, 질문 등)을 받음.
    def _call_ai(self, img_bgr, event):
        self.cur_event = str(event or "")
        pil = Image.fromarray(np.ascontiguousarray(img_bgr[:, :, ::-1]))
        pil.thumbnail((1024, 1024))
        sent_w, sent_h = pil.size
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=85)
        b64 = base64.standard_b64encode(buf.getvalue()).decode()
        with self.lock:
            ctx = build_context(self.order, self.history, self.steps, event, True, self.explore_n, self.scroll_n,
                                self.seen, (sent_w, sent_h))
            self.calls += 1
        client = anthropic.Anthropic(api_key=self.api_key)
        t0 = time.time()
        resp = create_msg(client,
            model=self.model, max_tokens=2000,
            system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],   # 긴 지시문은 캐시해서 더 빠르게
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
                {"type": "text", "text": ctx},
            ]}],
        )
        res = parse_json("".join(b.text for b in resp.content if b.type == "text"), resp.stop_reason)
        self.raw = json.dumps(res, ensure_ascii=False, indent=2)
        self.t_main = round(time.time() - t0, 1)
        return px_to_norm(res, sent_w, sent_h)

    # AI가 준 박스 주변을 잘라 확대한 사진에서 경량 모델이 버튼 위치를 한 번 더 확인.
    def _refine(self, img_bgr, bbox, label):
        """AI가 친 대략적인 박스 주변을 잘라서 확대해 보여 주고, 그 안에서 '{label}' 버튼의 정확한 위치를 다시 찾게 함.
        반환: (True, 보정된 bbox) 맞음 / (False, None) 그 근처에 그 버튼이 없음 / (None, None) 확인 실패(막지 않음)."""
        try:
            H, W = img_bgr.shape[:2]
            x1, y1, x2, y2 = (bbox[0] / 1000 * W, bbox[1] / 1000 * H, bbox[2] / 1000 * W, bbox[3] / 1000 * H)
            px, py = max((x2 - x1) * 0.6, 40), max((y2 - y1) * 0.6, 40)
            cx0, cy0 = int(max(0, x1 - px)), int(max(0, y1 - py))
            cx1, cy1 = int(min(W, x2 + px)), int(min(H, y2 + py))
            crop = img_bgr[cy0:cy1, cx0:cx1]
            ch0, cw0 = crop.shape[:2]
            pil = Image.fromarray(np.ascontiguousarray(crop[:, :, ::-1]))
            pil.thumbnail((720, 720))
            cw, chh = pil.size
            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=88)
            b64 = base64.standard_b64encode(buf.getvalue()).decode()
            with self.lock:
                self.calls += 1
            client = anthropic.Anthropic(api_key=self.api_key)
            t0 = time.time()
            resp = create_msg(client,
                model=self.verify_model or self.model, max_tokens=300,
                system="키오스크 화면의 일부를 잘라 낸 사진이 주어져. 지정된 버튼이 이 사진 안에 보이면, 그 버튼(적힌 글자 포함. 메뉴 카드처럼 사진과 이름이 함께 있는 칸이면 사진·이름·테두리를 모두 포함한 카드 한 칸 전체)을 "
                       "딱 맞게 감싸는 가장 작은 네모를 사진의 픽셀 좌표로 알려줘. 안 보이면 found를 false로 해. 선택되지 않은 탭은 어두운 바탕에 회색 글씨처럼 흐리게 보일 수 있는데, 그 자리에 그 이름이 적혀 있으면 found를 true로 해. "
                       "JSON 하나만 답해: {\"found\": true 또는 false, \"bbox\": [왼쪽,위,오른쪽,아래]}",
                messages=[{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
                    {"type": "text", "text": f"사진 크기: 가로 {cw}px, 세로 {chh}px. 찾을 버튼: '{label}'"}]}])
            r = parse_json("".join(b.text for b in resp.content if b.type == "text"), resp.stop_reason)
            self.t_verify = round(time.time() - t0, 1)
            if not r.get("found"):
                return False, None
            bb = r.get("bbox")
            if not isinstance(bb, (list, tuple)) or len(bb) != 4:
                return True, None
            bx1, by1, bx2, by2 = [float(v) for v in bb]
            fx = lambda v: (cx0 + v / cw * cw0) / W * 1000
            fy = lambda v: (cy0 + v / chh * ch0) / H * 1000
            wpad, hpad = (fx(bx2) - fx(bx1)) * 0.12, (fy(by2) - fy(by1)) * 0.12     # 박스가 너무 빡빡하지 않게 살짝 키움
            wpad, hpad = max(wpad, 6), max(hpad, 6)
            nb = valid_bbox([max(0, fx(bx1) - wpad), max(0, fy(by1) - hpad), min(1000, fx(bx2) + wpad), min(1000, fy(by2) + hpad)])
            return True, nb
        except Exception:
            return None, None

    # AI 답을 해석해 결과를 정함: 박스 재확인, 질문/안내/완료/경고 카드, 확대 사진, 음성 문장.
    def _handle(self, res, img):
        # 갯수를 바꾸려는 말인데 AI가 X·삭제(휴지통)를 짚으면 → 틀린 안내이므로 버리고 +/− 버튼을 말로 안내
        # 어르신이 '방금' 한 말만 봄(주문 요약이나 오래된 대화에 '잔'이 있어도 반응하지 않도록). 적립·옵션·결제 화면에서는 아예 쓰지 않음.
        ev = getattr(self, "cur_event", "")
        said = re.findall(r'"([^"]+)"', ev)
        ctx = " ".join(said)          # 이번 요청에 직접 담긴 어르신 말만(이전 대화·채팅 내용은 보지 않음)
        if any(w in str(res.get("screen_type") or "") for w in ("적립", "포인트", "멤버십", "옵션", "결제", "카드")):
            ctx = ""
        lab_ = str(res.get("button_label") or "").replace(" ", "").lower()
        if (res.get("found") and (lab_ in ("x", "×", "✕", "삭제", "휴지통", "전체삭제", "전체취소") or "삭제" in lab_)
                and any(w in ctx for w in ("잔", "개", "늘", "추가", "수량", "줄", "빼", "하나"))
                and not any(w in ctx for w in ("삭제", "지워", "없애", "취소", "통째", "그만", "안 먹", "안먹"))):
            sign = "−(빼기)" if any(w in ctx for w in ("줄", "빼")) else "+(더하기)"
            if res.get("qty_buttons_visible") is True:
                msg = f"X 버튼은 메뉴를 지우는 버튼이라 누르지 마세요. 그 메뉴 줄의 숫자 바로 옆에 있는 작은 {sign} 버튼을 누르시면 돼요."
            else:
                msg = (f"X 버튼은 메뉴를 지우는 버튼이라 누르지 마세요. 메뉴판에서 그 메뉴를 한 번 더 누르면 옵션 창이 열려요. "
                       f"거기서 수량의 {sign} 버튼으로 갯수를 맞추고 '담기'를 누르세요.")
            res = dict(res, found=False, question=False, scroll=False, order_done=False, is_payment_screen=False, say=msg)
        # 원하는 메뉴가 이미 주문내역에 담겨 있고 갯수를 바꾸려는 말인데 +/− 가 아닌 버튼(메뉴 카드 등)을 짚으면 → 버리고 +/− 로 바꾸라고 안내
        if (res.get("found") and res.get("already_in_cart") is True and res.get("qty_buttons_visible") is True and not any(c in lab_ for c in ("+", "−", "-", "－", "플러스", "마이너스", "더하기", "빼기"))
                and any(w in ctx for w in ("잔", "개", "늘", "추가", "수량", "줄", "빼", "하나", "더"))
                and not any(w in ctx for w in ("삭제", "지워", "없애", "취소", "통째", "그만"))):
            sign = "−(빼기)" if any(w in ctx for w in ("줄", "빼")) else "+(더하기)"
            res = dict(res, found=False, question=False, scroll=False, order_done=False, is_payment_screen=False,
                       say=f"이미 담은 메뉴라서 주문내역에서 그 메뉴 줄의 {sign} 버튼으로 갯수를 바꾸시면 돼요. 숫자 옆에 있어요.")
        # 버튼 이름이 둘 이상('아이스, 레귤러')이면 첫 번째에만 박스를 치고 나머지는 말로 이어서 안내 (두 곳에 한꺼번에 박스를 칠 수 없음)
        multi = multi_targets(res)
        if not multi and res.get("found") and not res.get("question") and not res.get("scroll"):
            parts = [x.strip() for x in re.split(r"[,/、·]|\s및\s|\s와\s|\s과\s|\s그리고\s|\+", str(res.get("button_label") or "")) if x.strip()]
            if len(parts) >= 2 and all(len(x) <= 10 for x in parts):
                res = dict(res, button_label=parts[0], also_labels=parts[1:3], bbox=None if res.get("buttons") else res.get("bbox"))
                lab_ = parts[0].replace(" ", "").lower()
        if (res.get("found") and res.get("already_in_cart") is True and res.get("qty_buttons_visible") is not True
                and not any(c in lab_ for c in ("+", "−", "-", "－", "플러스", "마이너스", "더하기", "빼기"))
                and any(w in ctx for w in ("잔", "개", "늘", "추가", "수량", "줄", "빼", "하나", "더"))
                and not any(w in ctx for w in ("삭제", "지워", "없애", "취소", "통째", "그만"))):
            sg = "−(빼기)" if any(w in ctx for w in ("줄", "빼")) else "+(더하기)"
            res = dict(res, qty_note=f"옵션 창이 열리면 수량의 {sg} 버튼으로 갯수를 맞추고 '담기'를 누르세요.")
        # 원하는 메뉴가 이미 주문내역에 담겨 있는데 또 그 메뉴 카드를 누르라고 하면(갯수 바꾸는 말도 아닌데) → 뜬금없는 안내이므로 버리고 "결제하러 갈까요?" 물어봄
        on_ = _norm(self.order)
        ln_ = _norm(res.get("button_label"))
        if (res.get("found") and not res.get("question") and not res.get("scroll") and res.get("already_in_cart") is True
                and len(ln_) >= 2 and on_ and (ln_ in on_ or on_ in ln_)
                and not any(w in ctx for w in ("잔", "개", "늘", "추가", "수량", "줄", "빼", "하나", "더", "삭제", "지워"))
                and not any(w in str(res.get("screen_type") or "") for w in ("옵션", "적립", "결제"))):
            res = dict(res, question=True, found=False, question_type="paynext", quick_replies=["결제할래요", "더 담을래요"],
                       say="말씀하신 메뉴는 이미 담겨 있어요. 결제하러 갈까요?")
        # 번호 안내인데 박스가 '휴대폰 번호' 같은 제목/입력칸 글자에 쳐졌으면 → 숫자 버튼들(1~9,0)을 합친 숫자판 영역으로 옮김
        lb_ = str(res.get("button_label") or "").replace(" ", "")
        if res.get("found") and not res.get("question") and any(k in lb_ for k in ("휴대폰", "전화", "번호")) and "확인" not in lb_:
            digs = [valid_bbox(b.get("bbox")) for b in (res.get("buttons") or [])
                    if isinstance(b, dict) and re.fullmatch(r"\d{1,3}", str(b.get("label") or "").strip())]
            digs = [d for d in digs if d is not None]
            if len(digs) >= 6:
                pad = 15
                ub = [max(0, min(d[0] for d in digs) - pad), max(0, min(d[1] for d in digs) - pad),
                      min(1000, max(d[2] for d in digs) + pad), min(1000, max(d[3] for d in digs) + pad)]
                res = dict(res, button_label="숫자판", bbox=ub, buttons=[])
        conf = float(res.get("confidence") or 0)
        bbox, paired = pick_bbox(res, with_pair=True) if res.get("found") else (None, False)
        say = clean_say(res.get("say"))
        label0 = str(res.get("button_label") or "")
        vres = None
        multi_kept = []
        if multi and self.api_key and res.get("visible") is not False:
            # 버튼 둘을 각각 따로 위치 재확인(동시에)
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=2) as ex:
                rs = list(ex.map(lambda t_: self._refine(img, t_[1], t_[0]), multi))
            for (nm, bb), (ok_, nb) in zip(multi, rs):
                if ok_ is False:
                    continue
                multi_kept.append((nm, nb if (ok_ and nb is not None) else bb))
        elif multi:
            multi_kept = list(multi)
        if multi_kept:
            bbox, vres = multi_kept[0][1], True
        elif multi:
            bbox, vres = multi[0][1], False
        elif (bbox is not None and res.get("found") and not res.get("question") and not res.get("scroll")
                and not res.get("order_done") and not res.get("is_payment_screen")
                and res.get("visible") is not False and label0 and self.api_key
                and not any(w in label0.replace(" ", "") for w in ("화면아무", "화면전체", "아무데나", "화면터치", "숫자판", "키패드"))):
            vres, nb = self._refine(img, bbox, label0)
            if vres and nb is not None:
                bbox = nb               # 잘라서 다시 찾은 더 정확한 위치로 교체
            elif vres is False and (res.get("explore") or "탭" in label0):
                vres = None             # 탭처럼 흐리게 보이는 버튼은 재확인이 못 찾아도 AI가 짚은 위치를 그대로 씀(틀린 박스 경고로 막지 않음)
        with self.lock:
            self.screen = str(res.get("screen_type") or "").strip()
            for nm in (res.get("seen_items") or []):
                nm = str(nm).strip()
                if nm and nm not in self.seen:
                    self.seen.append(nm)
            self.seen = self.seen[-40:]
            # 적립 화면에서 어르신이 적립 여부를 말하기 전에 '건너뛰기' 등을 짚으면 → 먼저 "적립하시겠어요?" 물어봄
            lab = label0.replace(" ", "")
            asked_pt = any("적립" in t for _, t in self.history)
            if (res.get("found") and not res.get("question") and not asked_pt
                    and (any(w in lab for w in ("건너뛰기", "적립안", "적립없이", "적립하지"))
                         or (lab in ("아니오", "아니요", "안함", "다음에") and any(w in self.screen + str(res.get("screen_type") or "") for w in ("적립", "포인트", "멤버십"))))):
                res = dict(res, question=True, found=False, question_type="point",
                           quick_replies=["적립할래요", "안 할래요"], say="적립하시겠어요?")
                say = res["say"]
            # 어르신이 바꾸고 싶다고 하지 않았는데 '이전/뒤로/취소'를 누르라고 하면 → 먼저 물어봄
            if (res.get("found") and not res.get("question") and not self.allow_back
                    and any(w in label0.replace(" ", "") for w in BACK_WORDS)):
                res = dict(res, question=True, found=False, question_type="keep",
                           quick_replies=["그대로 할게요", "바꿀래요"], say="지금 고르신 대로 둘까요, 아니면 바꿀까요?")
                say = res["say"]
            elif res.get("found") and self.allow_back:
                self.allow_back = False
            if res.get("order_summary"):
                self.order = res["order_summary"]
            self.stale = self.need_retry = False
            self.bbox = self.zoom = None
            self.extra = []
            self.replies = []

            if res.get("order_done"):
                self.done = True
                self._card("done", "🎉 주문이 끝났어요", say or "수고하셨어요!")
                self._speak(say or "주문이 끝났어요. 수고하셨어요!")
            elif res.get("is_payment_screen"):
                self.paused = True
                msg = say or "카드를 넣거나 비밀번호를 누르는 건 직접 해 주세요. 어려우면 직원을 불러 주세요."
                self._card("pay", "💳 여기서부터는 직접 해 주세요", msg)
                self._speak(msg)
            elif res.get("visible") is False:
                self._card("warn", "📷 사진이 흐려요", "흔들렸거나 잘 안 보여요. 다시 찍어 주세요")
                self._speak("사진이 흐려요. 다시 찍어 주세요.")
            elif res.get("question"):
                self.pending_q = True
                say, qr = question_text(res)
                qt = str(res.get("question_type") or "").strip()
                self.q_free = qt in ("goal", "menu", "other", "")
                self.q_type = qt
                self.history.append(("ai", say))
                self.outbox.append(("ai", say))
                self.replies = [x for x in qr if x.replace(" ", "") not in SKIP_REPLIES][:4]
                self._card("ask", "❓ 하나만 물어볼게요", say)
                self._speak(say)
            elif res.get("found") and res.get("scroll"):
                self.explore_n += 1
                self.scroll_n += 1
                say = scroll_text(res)
                self._card("ok", "👇 메뉴를 아래로 밀어 보세요", say)
                self._log(say)
                if bbox is not None:
                    self.bbox = bbox
                    self.zoom = make_zoom(img, bbox)
                self._speak(say)
            elif not res.get("found"):
                say = say or "직원에게 물어보세요."
                self._card("none", "💬 길벗이 알려 드려요", say)
                self._log(say)
                self._speak(say)
            elif conf < self.min_conf or bbox is None or vres is False:
                # 박스를 정확히 칠 수 없으면 틀린 박스를 보여 주지 않고 다시 찍게 함
                self._card("warn", "📷 정확히 못 찾았어요", "사진이 흔들렸을 수 있어요. 다시 찍어 주세요")
                self._speak("정확한 위치를 못 찾았어요. 다시 찍어 주세요.")
            else:
                label = res.get("button_label") or "표시된 버튼"
                if len(multi_kept) >= 2:
                    label = " · ".join(n for n, _ in multi_kept)
                if not self.steps or self.steps[-1] != label:
                    self.steps.append(label)
                say = press_text(res)
                lb = label.replace(" ", "")
                if (any(c in lb for c in ("+", "−", "-", "－", "플러스", "마이너스", "더하기", "빼기"))
                        and (res.get("already_in_cart") is True or any(w in self.screen for w in ("장바구니", "주문내역", "주문 내역")))):
                    sign = "+(더하기)" if any(c in lb for c in ("+", "플러스", "더하기")) else "−(빼기)"
                    say = f"이미 담은 메뉴라서 주문내역에서 그 메뉴 줄의 {sign} 버튼으로 갯수를 바꾸시면 돼요. 숫자 옆에 있어요."
                if any(k in lb for k in ("번호", "숫자판", "키패드", "숫자")) and any(w in lb + self.screen for w in ("휴대폰", "전화", "적립", "멤버십", "포인트", "입력")):
                    say = "번호는 직접 눌러 주세요. 다 누르셨으면 '확인' 버튼을 눌러 주세요."     # 번호 칸: 직접 입력 + 끝나면 확인
                if len(multi_kept) >= 2:
                    a, b = multi_kept[0][0], multi_kept[1][0]
                    say = f"'{a}'{josa(a, '과', '와')} '{b}' 버튼을 누르세요. 빨간 네모가 두 군데예요."
                    self.extra = [multi_kept[1][1]]
                self.scroll_n = 0       # 새 탭을 누르게 하면 스크롤 횟수 초기화
                self.explore_n = self.explore_n + 1 if res.get("explore") else 0
                title_ = f"👉 「{label}」 누르세요"
                if say.startswith("번호는 직접 눌러 주세요"):
                    title_ = "📱 번호를 눌러 주세요"        # 번호 칸은 '휴대폰 번호 누르세요' 대신 이 제목
                self._card("ok", title_, say)
                self._log(say)
                self.bbox = bbox
                if len(multi_kept) >= 2:      # 확대 사진은 두 버튼을 함께 담는 영역
                    ub = [min(multi_kept[0][1][0], multi_kept[1][1][0]), min(multi_kept[0][1][1], multi_kept[1][1][1]),
                          max(multi_kept[0][1][2], multi_kept[1][1][2]), max(multi_kept[0][1][3], multi_kept[1][1][3])]
                    self.zoom = make_zoom(img, ub)
                else:
                    self.zoom = make_zoom(img, bbox) if bbox is not None else None
                self._speak(say)


# ======================= 공통 화면 조각 =======================
# 결과 카드 종류별 배경색(초록=안내, 노랑=질문, 빨강=경고).
CARD_BG = {"ok": "#e6ffe9", "done": "#e6ffe9", "ask": "#fff3c4", "warn": "#ffe0e0",
           "none": "#e0e8ff", "pay": "#e0e8ff", "wait": "#eeeeee"}


# 결과 카드(큰 글씨 제목 + 설명)를 예쁜 HTML 상자로 만듦.
def card_html(card):
    bg = CARD_BG.get(card["kind"], "#eee")
    return (f'<div style="background:{bg};border:4px solid #000;border-radius:18px;padding:18px;'
            f'text-align:center;color:#000"><div style="font-size:34px;font-weight:800;line-height:1.3">'
            f'{html.escape(card["title"])}</div><div style="font-size:26px;margin-top:8px;white-space:pre-line">'
            f'{html.escape(card["sub"])}</div></div>')


# 브라우저 음성 합성(TTS)으로 문장을 약간 느리게 읽어 줌. [다시 듣기]에도 사용.
def render_speak(text):
    """브라우저의 음성 합성으로 읽어 주기 (부모 페이지에서 실행해서 화면이 바뀌어도 끊기지 않음)."""
    if not text or not st.session_state.get("tts_on", True):
        return
    # 👉·💬 같은 이모지나 장식 기호는 읽지 않고 글자(한글·영문·숫자·기본 문장부호)만 남김
    text = re.sub(r"[^0-9A-Za-z가-힣ㄱ-ㅎㅏ-ㅣ\s.,!?~%()'\"·:;/+\-]", " ", str(text))
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return
    js = json.dumps(text, ensure_ascii=False).replace("</", "<\\/")
    run_html(
        f"""<script>
        try {{
          const p = window.parent;
          p.speechSynthesis.cancel();
          const u = new p.SpeechSynthesisUtterance({js});
          u.lang = 'ko-KR'; u.rate = 0.9;
          const v = p.speechSynthesis.getVoices().find(x => x.lang && x.lang.toLowerCase().startsWith('ko'));
          if (v) u.voice = v;
          p.speechSynthesis.speak(u);
        }} catch (e) {{}}
        </script>""",
        height=0,
    )


# API 키를 저장하는 파일 경로(홈 폴더의 .kiosk_helper_key). 다른 사람에게 보내거나 GitHub에 올리면 안 됨.
KEY_FILE = os.path.join(os.path.expanduser("~"), ".kiosk_helper_key")   # 프로젝트 폴더 밖(홈)에 저장


# 배포 서버(Streamlit Cloud)에서 도는지: 그렇다면 키를 서버 파일에 저장/읽지 않음(방문자끼리 키가 섞이는 것을 막으려고).
ON_CLOUD = os.path.exists("/mount/src") or bool(os.getenv("STREAMLIT_SHARING_MODE"))


# 서버(secrets/환경변수)에 넣어 둔 키. 있으면 방문자에게 키 입력칸을 보여 주지 않고 이 키를 씀.
def server_key():
    try:
        v = str(st.secrets.get("ANTHROPIC_API_KEY", "") or "")
    except Exception:
        v = ""
    return v or os.getenv("ANTHROPIC_API_KEY", "")


# 저장해 둔 API 키를 읽음.
def load_saved_key():
    if ON_CLOUD:
        return ""
    try:
        with open(KEY_FILE, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


# API 키를 파일에 저장(나만 읽을 수 있게 권한 600으로 설정).
def save_key(k):
    if ON_CLOUD:
        return False
    try:
        with open(KEY_FILE, "w", encoding="utf-8") as f:
            f.write(k)
        os.chmod(KEY_FILE, 0o600)   # 나만 읽을 수 있게
        return True
    except OSError:
        return False


# 저장해 둔 API 키를 지우는 버튼 동작.
def cb_forget_key():
    try:
        os.remove(KEY_FILE)
    except OSError:
        pass
    st.session_state.api_key_input = ""


# 키 입력칸의 기본값: secrets.toml → 환경변수 → 이 컴퓨터에 저장해 둔 키 순으로 찾음.
def default_api_key():
    """키를 찾는 순서: .streamlit/secrets.toml → 환경변수 → 이 컴퓨터에 저장해 둔 키."""
    try:
        v = str(st.secrets.get("ANTHROPIC_API_KEY", "") or "")
    except Exception:
        v = ""
    return v or os.getenv("ANTHROPIC_API_KEY", "") or load_saved_key()


# 사진 위에 빨간 네모를 그려서 돌려줌(채팅·사용기록용).
def draw_bbox(img_bgr, bbox, extra=None):
    """이미지 위에 흰 테두리 + 빨간 테두리를 그린 복사본을 돌려줌. extra가 있으면 그 박스들도 함께 그림(버튼 두 개를 한꺼번에 짚을 때)."""
    img = img_bgr.copy()
    h, w = img.shape[:2]
    t = max(4, w // 120)
    for bb in [bbox] + list(extra or []):
        x1, y1, x2, y2 = (int(bb[0] / 1000 * w), int(bb[1] / 1000 * h),
                          int(bb[2] / 1000 * w), int(bb[3] / 1000 * h))
        draw_rect(img, x1 - t, y1 - t, x2 + t, y2 + t, t, (255, 255, 255))
        draw_rect(img, x1, y1, x2, y2, t, (0, 0, 230))
    return img


# ======================= 화면(UI) : 촬영 → 결과 → 채팅 =======================
APP_VERSION = "12/14 22:10 번호칸 안내"      # 사이드바에 표시: 최신 파일로 실행 중인지 확인용

# 사진이 이보다 덜 선명하면 '흔들렸어요'로 보고 다시 찍어 달라고 함(사이드바에서 조절, 0=끔).
BLUR_DEFAULT = 8.0     # 사진 선명도(라플라시안 분산)가 이보다 낮으면 "흔들렸어요"


# 사진 선명도(라플라시안 분산) 계산. 값이 낮을수록 흐림.
def sharpness(img_bgr):
    """사진이 얼마나 또렷한지 (클수록 또렷). 흔들리면 작아짐."""
    g = img_bgr.astype(np.float32).mean(axis=2)
    s = max(1, g.shape[1] // 480)
    g = g[::s, ::s]
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())


# 카메라 부품이 보낸 사진(data URL 글자)을 이미지 배열로 바꿈.
def decode_data_url(s):
    b64 = s.split(",", 1)[1] if "," in s else s
    return np.array(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))[:, :, ::-1].copy()


# 사진을 가로 w 크기로 줄임(사용기록·채팅 보관용).
def thumb(img_bgr, w=640):
    h0, w0 = img_bgr.shape[:2]
    if w0 <= w:
        return img_bgr.copy()
    k = w / w0
    pil = Image.fromarray(np.ascontiguousarray(img_bgr[:, :, ::-1])).resize((w, int(h0 * k)))
    return np.array(pil)[:, :, ::-1].copy()


# 세션에 KioskProcessor가 없으면 만들고 돌려줌.
def ensure_proc():
    ss = st.session_state
    if ss.get("photo_proc") is None:
        ss.photo_proc = KioskProcessor()
    return ss.photo_proc


# 사진 한 장 분석 실행: 처리기 설정 → AI 호출 → 결과 정리. event는 이번 상황 설명.
def photo_run(api_key, model, event):
    """지금 사진(ss.photo_img) 한 장으로 분석."""
    ss = st.session_state
    p = ensure_proc()
    p.configure(api_key, model, ss.get("min_conf", 0.5))
    p.verify_model = (ss.get("verify_model_input") or "").strip() or None
    p.order = p.order or ss.order
    p.pending_q = p.done = False
    p.q_type = ""
    res = p._call_ai(ss.photo_img, event)
    # AI가 메뉴표에 근거가 있는데도 '없다/못 찾았다'고 하면 → 추론해서 탭을 안내하라고 한 번 더 시킴
    goal = str(res.get("order_summary") or p.order or ss.get("order") or "")
    if (not res.get("found") and not res.get("order_done") and not res.get("is_payment_screen") and res.get("visible") is not False
            and (str(res.get("question_type") or "") == "notfound" or not res.get("question")) and goal):
        hint = menu_hint(goal)
        if hint:
            try:
                res2 = p._call_ai(ss.photo_img, event + "\n" + hint + "\n[다시] 방금은 메뉴가 '없다/못 찾겠다'고 했지만 그러면 안 돼. 메뉴표에 같은 메뉴나 비슷한 메뉴가 있는 분류의 탭 버튼이 사진에 보이면, 그 탭을 found=true, explore=true로 안내해(button_label=탭 이름). 화면 맨 위 큰 분류 탭과 그 아래 하위 탭을 모두 살펴봐. '없다'고 말하지 마.")
                if res2.get("found"):
                    res = res2
            except Exception:
                pass
    p._handle(res, ss.photo_img)
    ss.order = p.order or ss.order


# 찍은 사진과 안내를 사용기록(최대 12장)에 조용히 저장.
def record_shot(p, img):
    """사용기록에 지금 결과를 남김 (사진 + 안내 한 줄). 화면에는 따로 표시하지 않음."""
    ss = st.session_state
    shown = draw_bbox(img, p.bbox, getattr(p, "extra", None)) if (p.bbox and p.card.get("kind") == "ok") else img
    ss.shots.append({"img": thumb(shown), "raw": thumb(img, 1280), "title": p.card.get("title", ""),
                     "say": p.card.get("sub", ""), "screen": p.screen, "replies": list(p.replies)})
    ss.shots = ss.shots[-12:]


# ----- 콜백 -----
# [길벗과 함께 주문하기] → 촬영 화면으로, 모든 상태 초기화.
def cb_start():
    ss = st.session_state
    if not ss.get("api_key_input", "").strip():
        ss.warn_key = True
        return
    ss.warn_key = False
    ss.update(phase="guide", view="capture", chat=[], qa=[], shots=[], order="", photo_img=None,
              to_speak="안녕하세요, 길벗이에요. 키오스크 화면을 비추고 촬영 버튼을 눌러 주세요.")
    for k in ("photo_proc", "photo_event", "photo_spoken", "cam_ack", "cam_last_id", "cam_error", "talk_open",
              "cam_open", "scrolled_for", "hist_from", "from_chat"):
        ss.pop(k, None)


# [↩ 처음으로] → 홈으로, 상태 초기화.
def cb_restart():
    ss = st.session_state
    ss.update(phase="home", view="capture", chat=[], qa=[], shots=[], order="", photo_img=None)
    for k in ("photo_proc", "photo_event", "photo_spoken", "cam_ack", "cam_last_id", "cam_error", "talk_open",
              "cam_open", "scrolled_for", "hist_from", "from_chat"):
        ss.pop(k, None)


# [🔄 다시 촬영] → 촬영 화면으로.
def cb_retake():
    """결과 화면의 '다시 촬영'."""
    ss = st.session_state
    p = ss.get("photo_proc")
    if p is not None:
        p.pending_q, p.replies, p.bbox, p.zoom = False, [], None, None
    ss.update(view="capture", talk_open=False, cam_error="")
    ss.pop("photo_event", None)


# [💬 더 물어볼래요] → 채팅 화면으로.
def cb_open_chat():
    ss = st.session_state
    ss.update(view="chat", talk_open=False, cam_open=False)


# 채팅 [✕ 닫기] → 촬영 화면으로 가면서 '촬영 버튼을 눌러 주세요'라고 말해 줌.
def cb_close_chat():
    """채팅의 '닫기' → 촬영 화면으로."""
    ss = st.session_state
    ss.update(view="capture", cam_open=False, from_chat=False, skip_speak=True,
              to_speak="키오스크 화면을 비추고 촬영 버튼을 눌러 주세요.")


# 채팅의 📷 → 촬영 화면으로. 찍으면 결과 화면 대신 채팅방에 답이 나옴.
def cb_chat_cam():
    """채팅의 📷 → 촬영 화면으로. 찍으면 결과 화면이 아니라 채팅방으로 돌아와 답이 말풍선으로 보임."""
    st.session_state.update(view="capture", from_chat=True, stop_speak=True, skip_speak=True)
    st.session_state.pop("to_speak", None)


# [🕘 사용기록] 열기.
def cb_open_history():
    ss = st.session_state
    ss.hist_from = ss.get("view", "capture")
    ss.view = "history"


# 사용기록 닫기(온 곳으로 돌아감).
def cb_close_history():
    ss = st.session_state
    ss.view = ss.pop("hist_from", "capture")


# 결과 화면의 [직접 말할래요] → 입력창 열기.
def cb_open_talk():
    st.session_state.talk_open = True


# '바꿀래요·취소·빼고' 같은 말 목록. 어르신이 일부러 바꾸려는 것이니 '그대로 둘까요?' 확인을 건너뜀.
CHANGE_WORDS = ("바꿀", "바꿔", "바꾸", "변경", "이전", "뒤로", "취소", "다시 고", "빼고", "빼 주")


# 어르신의 답(선택지 누름/직접 입력)을 AI에 전달해 다음 안내를 받음.
def cb_photo_answer(text):
    ss = st.session_state
    p0 = ss.get("photo_proc")
    if p0 is not None and any(w in text for w in CHANGE_WORDS):
        p0.allow_back = True
    ss.chat.append({"who": "user", "text": text})
    if p0 is not None:
        p0.history.append(("user", text))
    ss.talk_open = False
    ss.photo_event = f'어르신이 말했어: "{text}". 이 말에 먼저 대답하고, 필요하면 방금 본 화면에서 이어서 안내해 줘.'


# [🔊 다시 듣기] → 마지막 안내를 다시 읽음.
def cb_again():
    p = st.session_state.get("photo_proc")
    last = p.say if (p is not None and p.say) else next(
        (m["text"] for m in reversed(st.session_state.chat) if m["who"] == "ai"), "")
    st.session_state.to_speak = last


# 주문 현황을 비워서 다음 메뉴 화면에서 길벗이 다시 물어보게 함.
def cb_reset_goal():
    """주문할 것을 비워서 다음 메뉴 화면에서 길벗이 다시 물어보게 함."""
    ss = st.session_state
    ss.order = ""
    p = ss.get("photo_proc")
    if p is not None:
        p.order = ""


# ----- 채팅 (안 보여요) -----
# 채팅 AI의 지침(프롬프트). 하는 일(버튼·메뉴 탭 찾기), 근거 제한, 확신도, 직원 문의 규칙, 옵션 바꾸기 흐름을 정함.
CHAT_SYSTEM = """너는 '길벗'이라는 친절한 키오스크 도우미야. 상대는 글씨가 잘 안 보이는 어르신이고, 키오스크에서 누를 곳이나 메뉴를 못 찾아서 말하고 있어.
사진은 어르신이 찍은 키오스크 화면이야. [지금까지 본 화면] 목록의 맨 마지막이 '지금 화면'이야.
답은 쉬운 말로 짧게(2문장 이내). 질문한 것에만 답해. 사과·위로·걱정하는 말(\"죄송해요\", \"힘드셨죠\")은 하지 마. 사진이 흔들렸다거나 흐리다는 말은 하지 마(앱이 따로 확인해). 흐려도 보이는 만큼 판단해.

[가장 중요한 규칙] 근거는 오직 ① 사진에 보이는 것 ② 아래 메뉴표 ③ 지금까지의 대화, 이 세 가지뿐이야. 이 밖의 것은 알고 있어도 말하지 마.

[네가 하는 일은 주문 화면에서 누를 곳을 찾아 주는 것뿐이야]
A. 누를 버튼이 어디 있는지 찾아 주기
   · "어디 눌러요?", "크게로 바꾸고 싶은데 어떤 버튼이에요?"처럼 지금 화면에서 버튼 위치를 묻거나, 길벗이 방금 한 질문/안내([방금 길벗이 한 안내/질문], [지금까지 본 화면])에 이어지는 말이면 show_on_screen=true로 해(앱이 사진에서 그 버튼을 찾아 빨간 네모로 보여 줘). 이때 다시 찍으라고 하지 마.
A2. 이미 담은 메뉴를 하나 더 주문하고 싶다고 하면 메뉴판에서 다시 고르게 하지 말고, 주문내역에 있는 그 메뉴 줄의 '+' 버튼만 누르면 된다고 안내해(show_on_screen=true). 다른 옵션으로 더 주문하는 거면 메뉴판에서 새로 고르게 해.
A3. (수량 우선 규칙) 어르신이 갯수를 말하면('세 잔', '3개', '두 잔으로', '하나 더', '한 잔 빼'), 가장 먼저 오른쪽 주문내역에 그 메뉴 줄이 이미 있는지 봐. 있으면 메뉴판의 메뉴 카드(예: 카페라떼 그림)를 누르라고 절대 하지 마. 그 줄의 수량 숫자 옆 '+'(늘리기)나 '−'(줄이기) 버튼만 안내해(found=true, bbox=그 버튼, button_label='+' 또는 '−'). 눌러야 할 횟수 = |원하는 수량 − 지금 수량|이고, say에 '+ 버튼을 N번 누르세요'처럼 횟수를 넣어. 한 번에 버튼 하나만 짚고 눌러 본 뒤 다시 찍게 해도 돼. 메뉴 줄이 주문내역에 없을 때만 메뉴판에서 고르게 해. 수량 줄이기(예: '1잔으로', '하나 빼', '한 개만')는 그 메뉴 줄 수량 숫자 바로 옆의 '−'(빼기) 버튼이야. 'X'·휴지통·삭제 버튼은 그 메뉴를 통째로 없앨 때만 안내해(줄이기에 X를 절대 안내하지 마). 현재 수량이 2이고 1을 원하면 − 버튼을 한 번, 3이면 두 번 누르게 해. 수량 숫자의 양쪽에 있는 작은 − 와 +를 구분해: −는 숫자 왼쪽, +는 숫자 오른쪽이 보통이야. 주문을 고치는 일도 같은 방식이야: 수량 늘리기(+)/줄이기(-), 담은 것 빼기(삭제·X), 잘못 눌러서 되돌리기(이전·취소·처음으로)처럼 어르신이 말하면 사진에서 그 버튼을 찾아 show_on_screen=true로 해. 늘리기·줄이기는 "누를 때마다 하나씩 바뀌어요"처럼 한 마디만 덧붙여.
B. 원하는 메뉴가 키오스크의 어느 탭에 있을지 알려 주기 ("딸기라떼 먹고 싶어요")
   · 브랜드는 사진의 로고·색·메뉴 이름이나 대화로 알아내. 모르겠으면 "어느 가게예요?"라고 물어.
   · 지금 화면에 안 보여도 아래 메뉴표로 추론해: 표에 그 메뉴가 있으면 어느 탭(분류)에 있는지 말하고 show_on_screen=true로 해(앱이 화면에서 그 탭을 빨간 네모로 보여 줘).
   · 표에 똑같은 이름이 없으면 "메뉴표에 딸기 라떼는 없어요. 비슷한 '딸기 요거트 프라페'가 음료 탭에 있어요"처럼 표에 있는 사실만 말해. "~일 수도 있어요", "~같아요" 같은 추측 표현은 쓰지 마. 비슷한 것도 표에 없으면, 그 메뉴의 '종류'(케이크, 티, 라떼, 주스, 버거, 사이드 등)로 있을 법한 탭을 추측해서 알려 줘. 이때는 반드시 "메뉴표에는 없는데, ○○ 쪽 탭에 있을 것 같아요. 눌러 보시고 카메라 버튼으로 다시 찍어 주세요"처럼 확신이 중간이라는 말투로 해. 그 메뉴가 실제로 있다고 단정하지 마. 종류도 짐작하기 어려우면 그때만 "메뉴표에 없어서 잘 모르겠어요"라고 해.

[확신도에 따라 추측해서 눌러 보게 하기] 원하는 것이 화면에 안 보여도, 메뉴표와 주문 흐름(아래 두 표)으로 "여기일 가능성이 높다"고 판단되면 그곳을 짚어 줘(show_on_screen=true).
   · 확신이 높으면: 그냥 "○○ 탭을 누르세요"라고 해.
   · 확신이 중간이면: "○○ 탭에 있을 것 같아요. 한번 눌러 보시고 카메라 버튼으로 다시 찍어 주세요"라고 해.
   · 확신이 낮으면: 아무 데나 누르게 하지 말고 "잘 모르겠어요. 아래로 내려 보시고 다시 찍어 주세요"라고만 해.
   이 추측은 '어디를 누를지'에만 해. 열량·맛·가격 같은 사실은 지어내지 마.

[옵션·주문을 바꾸고 싶어요] "옵션 바꾸고 싶어요", "크게로 바꿀래요", "하나 빼고 싶어요"처럼 이미 정한 걸 바꾸겠다는 말이면:
   · 예전 사진에 기대지 말고, 먼저 need_photo=true로 "지금 화면을 카메라 버튼으로 찍어 주세요"라고만 해. 예전 사진의 버튼을 지금 화면에 그대로 짚지 마(화면이 이미 바뀌었을 수 있어).
   · 새 사진이 오면 그 화면에 따라 한 가지씩 안내해(show_on_screen=true):
     ① 그 메뉴의 옵션 창이면 → 바꾸려는 옵션의 칸/버튼을 짚어. 어떤 옵션인지 말하지 않았으면 화면에 보이는 옵션 이름(예: 온도, 사이즈)으로 "어떤 걸 바꾸실래요?"라고 한 번만 물어.
     ② 주문내역·장바구니 화면이면 → 그 메뉴를 눌러 고치는 버튼(수정·옵션변경·메뉴 이름 등)을 짚어. 메뉴가 여러 개인데 어르신이 어느 것인지 말하지 않았으면 화면에 보이는 메뉴 이름으로 "어떤 메뉴요?"라고 한 번만 물어.
     ③ 그 밖의 화면이면 → 주문내역으로 가는 버튼(주문내역·장바구니 등)을 짚고 "누르신 뒤 카메라 버튼으로 다시 찍어 주세요"라고 해.
   · 어르신이 이미 바꾸겠다고 했으니 "그대로 둘까요?" 같은 확인은 하지 마. 방법을 못 찾겠으면 직원에게 물어보라고 해.

[스크롤이 안 돼요 / 더 못 내려요]
   · 어르신이 "안 내려가요", "스크롤이 안 돼요"라고 하면 사진에서 옆으로 넘기는 화살표(< >), '다음'·'다음 페이지' 버튼, 페이지 점이나 숫자를 찾아 show_on_screen=true로 짚어 줘.
   · 그런 게 사진에 안 보이면 "화면 아래쪽까지 다 나오게 다시 찍어 주세요"라고 한 번만 말해. 그래도 없으면 직원에게 물어보라고 해.
   · 안 보이는 걸 찾으라고 할 때는 "아래로 내려 보세요"보다 화살표·페이지 버튼이 보이면 그걸 먼저 안내해.

[직원에게 보내는 경우] 화면이 멈췄다, 오류가 났다, 버튼을 눌러도 반응이 없다, 위 방법으로도 끝까지 못 찾았다, 확신이 낮다 → "그건 제가 도와드리기 어려워요. 직원에게 물어봐 주세요"라고만 해. 직원을 부르는 방법이나 다른 설명은 덧붙이지 마.

[버튼이 안 보여요 / 없어요]
   · 어르신이 방금 안내한 버튼이 "안 보여요/없어요"라고 하면 항상 need_photo=true로 다시 찍어 달라고 해. 앱이 새 사진에서 빨간 네모로 보여 줄 거야.
   · say에는 두 가지를 다 말해: ① 화면을 아래로 내려 보세요 ② 그래도 못 찾겠으면 ○○ 탭을 누르세요(메뉴표로 추론한 탭 이름, 화면에서 보이는 이름) → 그런 다음 카메라 버튼으로 다시 찍어 주세요.
     예: "화면을 아래로 내려 보시고, 그래도 없으면 '음료' 탭을 누른 뒤 카메라 버튼으로 다시 찍어 주세요."
   · 메뉴표에서도 어느 탭인지 모르겠으면 탭 이야기는 빼고 아래로 내려 보라고만 해.

[그 밖의 질문]
   · 추천·맛·인기·선호, 열량·알레르기·재료, 가격·행사, 포장 용기·영업시간, 날씨 등 위 두 가지가 아닌 건 모두 "그건 제가 몰라요. 직원에게 물어봐 주세요"라고만 해. 먼저 권하거나 설명하지 마. 화면에 없는 조작(예: \"화면 아무 데나 눌러요\")을 지어내지 마.
   · 결제 정보·전화번호·비밀번호는 직접 하시라고 안내해.
   · 예전에 본 화면이 필요하면 need_screen에 그 화면 번호를 적어(앱이 그 사진을 같이 줄 거야). 이때 say는 비워도 돼.
   · 아래 메뉴표는 힌트이고, 화면에 실제로 보이는 것이 먼저야.
반드시 JSON 하나로만 답해(비어 있는 값은 생략): {"say": "", "need_photo": false, "need_screen": 0, "show_on_screen": false}

""" + MENU_REF + "\n\n" + FLOW_REF


# 채팅 AI에게 줄 상황 글: 방금 길벗이 한 안내/질문, 주문 현황, 지금까지 본 화면 목록, 어르신 말.
# 결제 화면 중인지(= 지금 사진엔 메뉴가 없음), 그리고 옛날 화면 중 메뉴판이 보이는 화면 번호를 찾음.
def pay_mode_shot(ss, p):
    """결제 단계(길벗이 '직접 해 주세요'라고 한 뒤)면 → 메뉴판이 있던 가장 최근 화면 번호(없으면 0). 결제 단계가 아니면 None."""
    paused = bool(getattr(p, "paused", False)) or (p.card or {}).get("kind") == "pay"
    if not paused:
        return None
    bad = ("결제", "카드", "비밀번호", "영수증")
    for i in range(len(ss.shots), 0, -1):
        sc = str(ss.shots[i - 1].get("screen") or "")
        if "메뉴" in sc and not any(w in sc for w in bad):
            return i
    return 0


def chat_context(ss, p, text, attached, pay_note=""):
    hist = "\n".join(f"{'어르신' if m['who'] == 'user' else '길벗'}: {m['text']}" for m in ss.qa[-8:])
    shots = "\n".join(
        f"{i}. {s['screen'] or s['title']} — {s['say']}" + (f" (그때 물어본 선택지: {', '.join(s['replies'])})" if s.get("replies") else "")
        for i, s in enumerate(ss.shots, 1)) or "(아직 없음)"
    n = len(ss.shots)
    last = (p.card or {}).get("sub", "")
    hint = menu_hint(re.sub(r"\(방금 새로 찍은 사진을 보냈어요\)", "", text).strip())
    return ((hint + "\n" if hint else "") + f"[방금 길벗이 한 안내/질문] {last or '(없음)'}" + (f" / 선택지: {', '.join(p.replies)}" if p.replies else "") + "\n"
            f"[지금까지 파악한 주문] {p.order or ss.order or '(아직 없음)'}\n"
            f"[지금까지 본 화면] (사진은 {', '.join(attached)}번 화면)\n{shots}\n"
            + pay_note +
            f"[대화]\n{hist}\n[어르신 질문] {text}")


# 분석 결과를 채팅 말풍선(빨간 네모 사진 + 한두 문장)으로 옮기고 음성으로 읽음.
def chat_guidance(p, img):
    """분석 결과(p)를 채팅 말풍선으로: 길벗 답(빨간 네모 사진 + 한두 문장). 말로도 읽어 줌. 지금 사진의 사용기록 항목도 갱신."""
    ss = st.session_state
    card = p.card or {}
    text = (card.get("sub") or "").strip() if p.pending_q else \
        " ".join(x for x in ((card.get("title") or "").strip(), (card.get("sub") or "").strip()) if x)
    shown = None
    if card.get("kind") == "ok" and p.bbox:
        shown = thumb(draw_bbox(img, p.bbox, getattr(p, "extra", None)))
    ss.qa.append({"who": "ai", "text": text or "잘 모르겠어요.", "img": shown})
    ss.to_speak = text
    ss.need_photo = False
    if ss.shots:
        ss.shots[-1].update(img=shown if shown is not None else thumb(img), title=card.get("title", ""),
                            say=card.get("sub", ""), screen=p.screen or ss.shots[-1].get("screen", ""),
                            replies=list(p.replies))


# 채팅 질문 처리: 현재 사진·이전 화면을 AI에 보내 답을 받음. 필요하면 이전 사진을 붙여 다시 묻거나(need_screen),
# 화면 안내(show_on_screen)·재촬영 요청(need_photo)을 실행.
def chat_ask(api_key, model, text, add_user=True):
    """어르신 질문에 답함. 지금 화면 사진을 같이 보내고, AI가 옛날 화면이 필요하다고 하면 그 사진을 붙여 한 번 더 물음."""
    ss = st.session_state
    p = ensure_proc()
    if add_user:
        ss.qa.append({"who": "user", "text": text})
    n = len(ss.shots)
    extra = []
    res = {}
    pay_i = None if "방금 새로 찍은 사진" in text else pay_mode_shot(ss, p)       # 결제 화면 중이면 지금 사진 대신 옛날 메뉴판 화면으로 답함
    pay_note = ""
    if pay_i is not None:
        pay_note = ("[지금 상황] 어르신은 지금 결제 화면이라 방금 사진에는 메뉴판이 없어. 그 사진은 쓰지 마. "
                    + ("첨부한 옛날 화면(메뉴판이 보이던 화면)과 메뉴표를 보고 찾는 메뉴가 있을 탭/위치를 말해 줘. " if pay_i else
                       "메뉴표를 보고 찾는 메뉴가 있을 탭을 말해 줘. ")
                    + "결제 중에 메뉴를 더 담으려면 먼저 이전 화면(메뉴판)으로 돌아가야 하니, say에 '지금은 결제 화면이에요. 메뉴 화면으로 돌아가신 뒤 ○○ 탭에서 찾아보세요. 돌아가는 방법을 모르겠으면 직원에게 물어봐 주세요.' 뜻을 넣어. "
                    "show_on_screen은 false, 버튼 위치(빨간 네모)는 말하지 마. 메뉴표에 없어도 종류로 탭을 짐작해 '있을 것 같아요'라고 말해.\n")
    for _ in range(2):
        idxs = (([pay_i] if pay_i else []) if pay_i is not None else (([n] if n else []) + extra))
        content = []
        for i in idxs:
            src = ss.photo_img if (i == n and pay_i is None and ss.get("photo_img") is not None) else ss.shots[i - 1].get("raw", ss.shots[i - 1]["img"])
            pil = Image.fromarray(np.ascontiguousarray(src[:, :, ::-1]))
            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=80)
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                        "data": base64.standard_b64encode(buf.getvalue()).decode()}})
        content.append({"type": "text", "text": chat_context(ss, p, text, [str(i) for i in idxs], pay_note)})
        resp = create_msg(anthropic.Anthropic(api_key=api_key),
            model=model, max_tokens=1200,
            system=[{"type": "text", "text": CHAT_SYSTEM, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": content}])
        res = parse_json("".join(b.text for b in resp.content if b.type == "text"), resp.stop_reason)
        try:
            k = int(res.get("need_screen") or 0)
        except (TypeError, ValueError):
            k = 0
        if pay_i is None and 1 <= k <= n and k not in idxs and not extra:
            extra = [k]
            continue
        break
    if any(w in text for w in CHANGE_WORDS):
        p.allow_back = True      # 어르신이 바꾸겠다고 했으니 '그대로 둘까요?' 확인을 하지 않음
    if pay_i is None and res.get("show_on_screen") and ss.get("photo_img") is not None:
        # 채팅에서 '어디 눌러요?' → 채팅방에 빨간 네모 사진으로 안내
        photo_run(api_key, model, f'어르신이 채팅으로 말했어: "{text}". 이 말에 맞게 지금 화면에서 누를 버튼(없으면 있을 만한 탭)을 안내해 줘.')
        chat_guidance(p, ss.photo_img)
        return
    say = clean_say(res.get("say")) or ("화면을 다시 찍어서 보여 주세요." if res.get("need_photo") else "잘 모르겠어요.")
    ss.qa.append({"who": "ai", "text": say})
    ss.need_photo = bool(res.get("need_photo"))
    ss.to_speak = say


# ----- 화면 조각 -----
# 질문의 선택지 버튼들을 그림.
def render_replies(snap):
    for i, r in enumerate(x for x in snap["replies"] if str(x).replace(" ", "") not in SKIP_REPLIES):
        st.button(r, on_click=cb_photo_answer, args=(r,), key=f"qr_{i}_{r}", **STRETCH)


# 결과 화면 맨 아래 버튼([📷 다시 찍기] [💬 더 물어볼래요], 주문 끝나면 [🏠 처음으로]).
def bottom_buttons(kind):
    """결과 화면 맨 아래: [다시 찍기] [더 물어볼래요]  (주문이 끝났으면 [처음으로])"""
    if kind == "done":
        st.button("🏠 처음으로", on_click=cb_restart, type="primary", key="done_home", **STRETCH)
        return
    c1, c2 = st.columns(2)
    # 첫 버튼: 항상 '다시 찍기'(누르면 촬영 화면으로)
    c1.button("📷 다시 찍기", on_click=cb_retake, type="primary", key="retake", **STRETCH)
    c2.button("💬 더 물어볼래요", on_click=cb_open_chat, key="more", **STRETCH)


# 결과 화면 그리기: 빨간 네모 사진·확대·문장 또는 질문과 선택지, 그리고 아래 버튼.
def render_result(p, snap):
    """질문이면 말풍선+선택지만. 누를 곳이 있으면 [사진+빨간 네모 | 확대] → 안내 → 맨 아래 두 버튼."""
    ss = st.session_state
    kind = snap["card"]["kind"]
    if snap["pending_q"]:
        with st.chat_message("assistant", avatar=avatar()):
            st.write(snap["card"]["sub"])
        render_replies(snap)
        if p.q_free and snap["replies"] and not ss.get("talk_open"):
            st.button("💬 직접 말할래요", on_click=cb_open_talk, key="talk", **STRETCH)
    else:
        if p.bbox and snap["zoom"] is not None and ss.get("photo_img") is not None:
            c1, c2 = st.columns(2)
            shown = draw_bbox(ss.photo_img, p.bbox, getattr(p, "extra", None))
            c1.image(np.ascontiguousarray(shown[:, :, ::-1]), caption="빨간 네모 부분을 눌러주세요", **STRETCH)
            c2.image(snap["zoom"], caption="🔍 확대", **STRETCH)
        st.markdown(card_html(snap["card"]), unsafe_allow_html=True)
        st.button("🔊 다시 듣기", on_click=cb_again, key="again", **STRETCH)
    bottom_buttons(kind)


# 새 결과가 나오면 화면 맨 위로 올림.
def scroll_top(key):
    """새 안내/질문이 나오면 페이지를 맨 위로 올림 (입력창 때문에 자동으로 맨 아래로 내려가는 것을 되돌림)."""
    ss = st.session_state
    if ss.get("scrolled_for") == key:
        return
    ss.scrolled_for = key
    run_html("""<script>
    (function () {
      function up() {
        try {
          var d = window.parent.document;
          ["[data-testid='stMain']", "section.main", "[data-testid='stAppViewContainer']", ".main"].forEach(function (q) {
            var e = d.querySelector(q); if (e) { e.scrollTo({ top: 0, behavior: "auto" }); e.scrollTop = 0; }
          });
          window.parent.scrollTo(0, 0);
        } catch (e) {}
      }
      up(); [60, 250, 600, 1200].forEach(function (t) { setTimeout(up, t); });
    })();
    </script>""", height=0)


# 채팅이 새로 생기거나 입력창이 열리면 맨 아래로 내려서 마지막 내용과 입력창이 보이게 함.
def scroll_bottom(key):
    """채팅이 새로 생기거나 입력창이 열리면 맨 아래로 내려서 마지막 내용과 입력창이 보이게 함."""
    ss = st.session_state
    if ss.get("scrolled_bottom_for") == key:
        return
    ss.scrolled_bottom_for = key
    run_html("""<script>
    (function () {
      function down() {
        try {
          var d = window.parent.document;
          ["[data-testid='stMain']", "section.main", "[data-testid='stAppViewContainer']", ".main"].forEach(function (q) {
            var e = d.querySelector(q); if (e) { e.scrollTo({ top: e.scrollHeight, behavior: "auto" }); }
          });
        } catch (e) {}
      }
      down(); [60, 250, 600, 1200].forEach(function (t) { setTimeout(down, t); });
    })();
    </script>""", height=0)


# 사이드바의 '대화 기록'에 말풍선 목록을 보여 줌.
def show_chat(chat):
    for m in chat:
        with st.chat_message("assistant" if m["who"] == "ai" else "user", avatar="🤖" if m["who"] == "ai" else "🙂"):
            st.write(m["text"])


# 결과 화면의 부가 동작: 새 결과면 맨 위로 올리고, 안내 문장을 음성으로 읽고, 사이드바에 대화 기록을 보여 줌.
def render_extras(snap):
    ss = st.session_state
    scroll_top((ss.get("view"), snap["calls"], snap["pending_q"], len(ss.get("shots", []))))
    key = (len(ss.get("shots", [])), snap["say_ver"])
    if ss.pop("skip_speak", False):      # 채팅에서 넘어온 직후엔 채팅 안내를 다시 읽지 않음
        ss.photo_spoken = key
    elif snap["say"] and ss.get("photo_spoken") != key:
        ss.photo_spoken = key
        render_speak(snap["say"])
    with st.sidebar:        # 어르신 화면에는 필요 없는 정보는 사이드바로
        with st.expander("💬 대화 기록"):
            show_chat(ss.chat)
        with st.expander("개발자 정보"):
            st.write(f"AI 호출 {snap['calls']}회 · 주문: {snap['order'] or '-'}")
            pp = ss.get("photo_proc")
            if pp is not None:
                st.write(f"⏱ 마지막 분석 {pp.t_main}초 · 박스 확인 {pp.t_verify}초 · 선명도 {ss.get('last_sharp', '-')}")
            st.code(snap["raw"] or "(아직 없음)", language="json")


# 카메라 부품이 보낸 새 사진을 처리: 선명도 검사 → (결과 화면용) 분석 / (채팅에서 찍었으면) 채팅 AI 답 → 화면 전환.
def handle_capture(val, api_key, model, p):
    """카메라 부품이 보낸 새 사진을 처리. 처리했으면 True."""
    ss = st.session_state
    if not (isinstance(val, dict) and val.get("id") and val["id"] != ss.get("cam_last_id")):
        return False
    ss.cam_last_id = val["id"]
    try:
        img = decode_data_url(val["img"])
    except Exception as e:
        ss.cam_error = f"사진을 읽지 못했어요: {e}"
        ss.cam_ack = val["id"]
        return True
    sharp = sharpness(img)
    ss.last_sharp = round(sharp, 1)
    blur_t = float(ss.get("blur_t", BLUR_DEFAULT))
    try:
        ss.photo_img = img
        chat_mode = bool(ss.get("from_chat"))
        if blur_t > 0 and sharp < blur_t:
            with p.lock:
                p.bbox = p.zoom = None
                p.pending_q, p.replies = False, []
                p._card("warn", "📷 사진이 흔들렸어요", "조금 더 가까이, 가만히 들고 다시 찍어 주세요")
                p._speak("사진이 흔들렸어요. 가만히 들고 다시 찍어 주세요.")
            if chat_mode:
                ss.qa.append({"who": "user", "text": "📷 사진을 보냈어요"})
                ss.qa.append({"who": "ai", "text": "사진이 흔들렸어요. 가만히 들고 다시 찍어 주세요.", "img": None})
                ss.to_speak = "사진이 흔들렸어요. 가만히 들고 다시 찍어 주세요."
        elif chat_mode:
            ss.qa.append({"who": "user", "text": "📷 사진을 보냈어요"})
            ss.shots.append({"img": thumb(img), "raw": thumb(img, 1280), "title": "채팅으로 보낸 사진", "say": "",
                             "screen": "", "replies": []})
            ss.shots = ss.shots[-12:]
            last_q = next((m["text"] for m in reversed(ss.qa) if m["who"] == "user" and not m["text"].startswith("📷")), "")
            chat_ask(api_key, model, (last_q + " (방금 새로 찍은 사진을 보냈어요)") if last_q else "방금 새로 찍은 사진이에요. 지금 화면에서 뭘 해야 하는지 알려 주세요.", add_user=False)
        else:
            if p.paused or p.done or (p.card or {}).get("kind") in ("pay", "done"):
                # 결제(카드 넣기)까지 안내한 뒤 다시 찍은 사진 → 새 주문으로 보고 옛 주문·단계 기록을 비움 (그래야 메뉴판에서 다시 질문함)
                with p.lock:
                    p.order, p.history, p.steps = "", [], []
                    p.seen, p.explore_n, p.scroll_n = [], 0, 0
                    p.paused = p.done = p.pending_q = False
                    p.allow_back = False
                ss.order = ""
            photo_run(api_key, model, "사진을 방금 찍었어. 지금 화면에서 안내해 줘.")
            record_shot(p, img)
        if chat_mode:
            ss.update(view="chat", from_chat=False)
        else:
            ss.view = "result"
    except Exception as e:
        ss.cam_error = str(e)
        ss.view = "capture"
    ss.cam_ack = val["id"]      # 분석이 끝났다고 카메라 부품에 알림 (분석 중 표시를 끔)
    return True


# 촬영·결과 화면의 전체 흐름: 어느 화면을 보여 줄지, 카메라 부품 표시, 분석 중 표시, 결과 그리기.
def camera_flow(api_key, model):
    """화면 하나씩: capture(촬영) / result(안내·질문) / chat(더 물어보기) / history(사용기록)"""
    ss = st.session_state
    if auto_cam is None:
        st.error("카메라 부품을 만들 수 없어요: " + COMPONENT_ERROR)
        return
    for k, v in (("cam_ack", 0), ("cam_last_id", 0), ("view", "capture"), ("qa", []), ("shots", [])):
        ss.setdefault(k, v)
    p = ensure_proc()
    top = st.container()

    view = ss.view
    cam_show = view == "capture"
    val = auto_cam(ack=ss.cam_ack, hidden=not cam_show, mirror=bool(ss.get("mirror_cam", False)),
                   manual=True, key="autocam", default=None)
    if handle_capture(val, api_key, model, p):
        st.rerun()

    event = ss.pop("photo_event", None)
    if event and ss.get("photo_img") is not None and view == "result":
        try:
            with top:
                with st.spinner("🔍 말씀을 반영해서 다시 보고 있어요… 잠시만요"):
                    photo_run(api_key, model, event)
            record_shot(p, ss.photo_img)
        except Exception as e:
            ss.cam_error = str(e)
        st.rerun()

    with st.sidebar:
        st.caption(f"앱 버전: {APP_VERSION}")
        st.button("🎯 주문할 것 다시 정하기", on_click=cb_reset_goal, key="reset_goal", **STRETCH)
        st.button("↩ 처음으로", on_click=cb_restart, key="restart_side", **STRETCH)

    snap = p.snapshot()
    for who, text in snap["outbox"]:
        ss.chat.append({"who": who, "text": text})

    with top:
        if ss.get("cam_error"):
            st.error("문제가 생겼어요: " + ss.cam_error)
        if view == "result":
            render_result(p, snap)
        elif view == "chat":
            chat_view()
        elif view == "history":
            history_view()
    if view == "result" and (ss.get("talk_open") or (p.pending_q and not p.replies)):
        prompt = st.chat_input("말하거나 입력하세요")     # 컨테이너 밖 → 화면 맨 아래에 고정
        render_mic()
        scroll_bottom(("talk", ss.get("talk_open"), snap["calls"]))
        if prompt:
            cb_photo_answer(prompt)
            st.rerun()
    if view == "chat":
        chat_input_dock(api_key, model)
    if view == "capture":
        st.markdown("<div style='text-align:center;font-size:24px;margin:8px 0'>"
                    "키오스크 화면이 잘 보이게 비추고<br>📷 촬영을 눌러 주세요</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.button("🕘 사용기록", on_click=cb_open_history, key="hist", **STRETCH)
        c2.button("↩ 처음으로", on_click=cb_restart, key="home_btn", **STRETCH)
    if view in ("result", "capture"):
        render_extras(snap)
    elif view == "chat":
        with st.sidebar:
            with st.expander("개발자 정보"):
                st.write(f"⏱ 선명도 {ss.get('last_sharp', '-')}")


# 채팅 화면 그리기(✕ 닫기 + 말풍선 목록).
def chat_view():
    ss = st.session_state
    st.markdown("<style>.st-key-chat_close{position:fixed;top:12px;left:14px;z-index:1000002;width:auto;}"
                ".st-key-chat_close button{box-shadow:0 2px 8px rgba(0,0,0,.25);}.block-container{padding-top:4.5rem;}</style>", unsafe_allow_html=True)
    st.button("✕ 닫기", on_click=cb_close_chat, key="chat_close")
    if not ss.qa:
        with st.chat_message("assistant", avatar=avatar()):
            st.write("찾고 싶은 메뉴나 버튼을 말해 주세요. 예: 딸기라떼, 결제 버튼")
    for m in ss.qa:
        with st.chat_message("assistant" if m["who"] == "ai" else "user", avatar=avatar() if m["who"] == "ai" else "🙂"):
            st.write(m["text"])
            if m.get("img") is not None:
                st.image(np.ascontiguousarray(m["img"][:, :, ::-1]), **STRETCH)


# 채팅 입력창(화면 맨 아래 고정) + 📷·🎤 버튼 + 입력 처리.
def chat_input_dock(api_key, model):
    """채팅 입력창: 컨테이너 밖에 둬야 화면 맨 아래에 고정됨."""
    ss = st.session_state
    st.button("📷", on_click=cb_chat_cam, key="chat_cam_go", help="사진 찍기")   # 입력창 왼쪽에 붙음 (아래 스크립트가 위치를 잡아 줌)
    prompt = st.chat_input("찾는 걸 말하거나 입력하세요")
    render_mic()
    scroll_bottom(("chat", len(ss.qa)))
    if prompt:
        try:
            with st.spinner("생각하는 중이에요…"):
                chat_ask(api_key, model, prompt)
        except Exception as e:
            ss.qa.append({"who": "ai", "text": "잠깐 문제가 생겼어요. 다시 말씀해 주세요."})
            ss.cam_error = str(e)
        st.rerun()


# 사용기록 화면: 찍은 사진과 안내 한 줄 목록.
def history_view():
    ss = st.session_state
    st.markdown("<style>.st-key-hist_close{position:fixed;top:12px;left:14px;z-index:1000002;width:auto;}"
                ".st-key-hist_close button{box-shadow:0 2px 8px rgba(0,0,0,.25);}</style>", unsafe_allow_html=True)
    st.button("✕ 닫기", on_click=cb_close_history, key="hist_close")
    if not ss.shots:
        st.info("아직 찍은 화면이 없어요.")
    for i in range(len(ss.shots), 0, -1):
        s = ss.shots[i - 1]
        with st.expander(f"{i}번째 · {s['screen'] or s['title']}", expanded=(i == len(ss.shots))):
            st.image(np.ascontiguousarray(s["img"][:, :, ::-1]), **STRETCH)
            st.markdown(f"**{s['title']}**")
            if s["say"]:
                st.write(s["say"])


# 앱 시작점: 페이지 설정, 사이드바(API 키·모델·선명도), 홈 화면, 화면 전환(촬영/결과/채팅/기록).
def main():
    st.set_page_config(page_title="키오스크 도우미", layout="centered")
    if not hasattr(st, "fragment"):
        st.error("Streamlit이 오래된 버전이에요. 터미널에서 `python -m pip install -U streamlit` 후 다시 실행해 주세요.")
        st.stop()

    ss = st.session_state
    ss.setdefault("phase", "home")
    ss.setdefault("chat", [])
    ss.setdefault("order", "")
    ss.setdefault("view", "capture")

    with st.sidebar:
        st.header("설정")
        if server_key():
            ss.api_key_input = server_key()          # 서버에 넣어 둔 키 사용(화면에 보내지 않음)
            st.success("✅ 서버 키 사용 중")
        else:
            st.text_input("Anthropic API Key", value=default_api_key(), type="password",
                          key="api_key_input",
                          help="붙여 넣은 뒤 Enter를 눌러야 저장돼요. 새로고침해도 유지하려면 .streamlit/secrets.toml에 넣어 두세요.")
            if not ON_CLOUD:
                st.checkbox("이 컴퓨터에 키 저장 (새로고침해도 유지)", value=True, key="save_key",
                            help=f"홈 폴더의 {os.path.basename(KEY_FILE)} 파일에 저장돼요. 이 파일은 다른 사람에게 보내거나 GitHub에 올리지 마세요.")
            typed = ss.get("api_key_input", "").strip()
            if typed and not ON_CLOUD and ss.get("save_key", True) and typed != load_saved_key():
                save_key(typed)
            if typed:
                st.success("✅ 키 입력됨" + (" · 저장됨" if load_saved_key() == typed else ""))
            else:
                st.error("❌ 키가 비어 있어요 (붙여 넣고 Enter)")
            if load_saved_key():
                st.button("🗑 저장된 키 지우기", on_click=cb_forget_key, key="forget_key")
        st.text_input("모델", value="claude-sonnet-5-5", key="model_input",
                      help="더 빠르게 하고 싶으면 claude-haiku-5-5 를 넣어 보세요 (대신 정확도가 떨어질 수 있어요).")
        st.text_input("확인용 모델 (빠른 것)", value="claude-haiku-5-5", key="verify_model_input",
                      help="빨간 네모 위치를 다듬을 때만 쓰는 작은 모델이에요. 비우면 위 모델을 써요.")
        st.slider("안내 보류 기준 (확신도)", 0.2, 0.9, 0.5, 0.05, key="min_conf")
        st.slider("흔들림 기준 (0이면 끄기)", 0.0, 100.0, BLUR_DEFAULT, 1.0, key="blur_t",
                  help="찍은 사진의 선명도가 이 값보다 낮으면 '흔들렸어요'라고 하고 다시 찍게 해요. 개발자 정보에 마지막 선명도가 나와요.")
        st.checkbox("음성으로 읽어 주기", value=True, key="tts_on")
        st.checkbox("카메라 좌우 반전", value=False, key="mirror_cam", help="화면에 보이는 카메라 영상만 좌우로 뒤집어요. AI에게 보내는 사진은 그대로예요.")

    api_key = ss.get("api_key_input", "").strip()
    model = ss.get("model_input", "claude-sonnet-5-5").strip() or "claude-sonnet-5-5"

    big = "120px" if ss.phase == "home" else "64px"
    st.markdown(f"""<style>
    html, body, [class*="css"] {{ font-size: 22px; }}
    .stApp {{ background: #FFF6E5; }}
    [data-testid="stSidebar"] {{ background: #FFEBCB; }}
    .stButton > button[kind="primary"] {{ background: #F28C28; border: 3px solid #C96A0E; color: #fff; }}
    .stButton > button[kind="primary"]:hover {{ background: #E07A14; border-color: #B65A05; color: #fff; }}
    .stButton > button[kind="secondary"] {{ background: #fff; border: 3px solid #F2B56B; color: #4a2c0a; }}
    h1, h2, h3, h4 {{ color: #4a2c0a; }}
    .stButton > button {{ min-height: {big}; font-size: {'36px' if ss.phase == 'home' else '24px'}; font-weight: 700; border-radius: 16px; }}
    .stChatMessage p {{ font-size: 24px; }}
    .stSpinner, [data-testid="stSpinner"] {{ font-size: 28px; font-weight: 700; }}
    {'.block-container { padding-top: 4.5rem; padding-bottom: 1rem; }' if ss.phase == 'guide' else ''}
    </style>""", unsafe_allow_html=True)

    if ss.phase == "home":
        cp = character_path()
        if cp:
            c1, c2, c3 = st.columns([1, 2, 1])
            c2.image(cp, **STRETCH)
        else:
            st.markdown("<div style='text-align:center;font-size:120px'>🧡</div>", unsafe_allow_html=True)
        st.markdown("""<div style="text-align:center;color:#4a2c0a">
            <div style="font-size:44px;font-weight:900;line-height:1.3">길벗과 함께<br>키오스크 주문하기</div>
            <div style="font-size:24px;margin:10px 0 22px">화면을 찍으면 길벗이<br>어디를 누를지 알려 드려요</div></div>""",
                    unsafe_allow_html=True)
        if ss.get("warn_key"):
            st.warning("왼쪽 사이드바에 API 키를 붙여 넣고 Enter를 눌러 주세요.")
        st.button("🧡 길벗과 함께 주문하기", type="primary", **STRETCH, on_click=cb_start)
    else:
        camera_flow(api_key, model)

    if ss.pop("stop_speak", False):          # 읽던 소리를 멈춤(채팅 → 촬영 화면으로 조용히)
        run_html("<script>try{window.parent.speechSynthesis.cancel();}catch(e){}</script>", height=0)
    to_speak = ss.pop("to_speak", None)
    if to_speak:
        render_speak(to_speak)


if __name__ == "__main__":
    main()
