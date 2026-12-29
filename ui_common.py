"""Shared Streamlit helpers: styling, cached data/models, shared state, the city map and small widgets."""
import html
import time

import plotly.graph_objects as go
import streamlit as st

import city
import data_gen
import ml
import ops

# Red, orange and green mean urgency and nothing else. Yellow means waiting or reserved.
URGENCY_COLOR = {0: "#1b6e2a", 1: "#b45309", 2: "#b42318"}
FREE, RESERVED, NEUTRAL = "#1b6e2a", "#eab308", "#9ca3af"
KIND_COLOR = {"hospital": "#1d4ed8", "station": "#475569", "area": "#9ca3af"}
REFRESH_SECONDS = 5         # how often the live parts of a screen update on their own

CSS = """
.block-container {padding-top: 3.5rem; max-width: 1560px;}
[data-testid="stMetric"] {background: #f4f6fa; border-radius: 4px; padding: 10px 14px;}

.page-title {font-size: 1.7rem; font-weight: 700; margin: 0;}
.page-sub {color: #4b5563; margin: 2px 0 8px 0;}
.meta {color: #4b5563; font-size: .88rem;}

.urg {font-weight: 700;}
.block {border: 1px solid #e5e7eb; border-left: 4px solid #9ca3af; border-radius: 4px; padding: 10px 14px;}
.block ul {margin: 4px 0 0 0; padding-left: 1.2rem;}
.block .title {font-size: 1.1rem;}
.bed {min-height: 118px;}

.tbl {overflow: auto; max-height: 440px; border: 1px solid #e5e7eb; border-radius: 4px;}
.tbl table {width: 100%; border-collapse: collapse; font-size: .88rem;}
.tbl th {position: sticky; top: 0; background: #f4f6fa; text-align: left; font-weight: 600;}
.tbl th, .tbl td {padding: 6px 10px; border-bottom: 1px solid #e5e7eb; white-space: nowrap;}
.tbl td.wrap {white-space: normal;}
""" + "".join(
    f'[class*="st-key-case-u{u}-"] {{border-left: 4px solid {c};}}\n' for u, c in URGENCY_COLOR.items())


def inject_css():
    st.html(f"<style>{CSS}</style>")


# ------------------------------------------------------------------ data / models (cached)
@st.cache_data
def load_data():
    return data_gen.make_incidents()


@st.cache_resource
def model_results():
    """The five classifiers for the vitals with their test scores."""
    return ml.train_all(load_data())


@st.cache_resource
def models():
    """The second opinions: one tree for the call (stage 1), five models for the vitals (stage 2)."""
    return {"call": {"Decision tree": ml.train_call_tree(load_data())["model"]},
            "vitals": {name: r["model"] for name, r in model_results().items()}}


@st.cache_resource
def regression():
    return ml.train_regression(load_data())["Linear Regression"]["model"]


@st.cache_resource
def graph():
    return city.build_graph()


@st.cache_resource
def station_sites(k, high_only):
    return ml.cluster_incidents(load_data(), k, high_only)


@st.cache_data
def station_elbow():
    return ml.elbow(load_data()).set_index("k")


@st.cache_resource
def _store():
    return ops.load_state()


def state():
    """The live state, shared by every session. Pass it to the actions in ops.py; draw from view()."""
    return _store()


def user():
    """The signed-in admin, or None."""
    u = st.session_state.get("user")
    return u if ops.is_admin(u) else None


def view():
    """A private copy of the state for drawing."""
    if user() is None:          # signed out while a live part of the page was still updating
        st.stop()
    return ops.snapshot(state(), user())


live = st.fragment(run_every=REFRESH_SECONDS)      # decorator: this part of the page updates on its own


# ------------------------------------------------------------------ actions and messages
def notify(kind, text, place="main"):
    """Keep a message for this user. It stays through the automatic updates for 20 seconds."""
    st.session_state[f"notice_{place}"] = (kind, text, time.time() + 20)


def notice(place="main"):
    kind, text, until = st.session_state.get(f"notice_{place}", (None, "", 0))
    if kind and time.time() < until:
        (st.error if kind == "error" else st.success)(text)


def act(action, done, *args, place="main"):
    """Run an action from ops.py as the admin and show the result. True if it worked."""
    try:
        action(state(), user(), *args)
    except ValueError as e:
        notify("error", str(e), place)
        return False
    notify("ok", done, place)
    return True


# ------------------------------------------------------------------ small widgets
def esc(x):
    return html.escape(str(x))


def page_header(title, subtitle):
    st.html(f'<p class="page-title">{esc(title)}</p><p class="page-sub">{esc(subtitle)}</p>')


def urgency_text(u, suffix=""):
    """The urgency as a coloured bold word (HTML)."""
    return f'<span class="urg" style="color:{URGENCY_COLOR[int(u)]}">{ops.URGENCY[int(u)]}{suffix}</span>'


def rating_block(r, caption):
    """A rating from triage.py with the reasons for it, the second opinion and the reasoning steps."""
    u, reasons = r["urgency"], r["reasons"]
    items = "".join(f"<li>{esc(r)}</li>" for r in reasons)
    st.html(f'<div class="block" style="border-left-color:{URGENCY_COLOR[int(u)]}">'
            f'<div class="title">{urgency_text(u, " urgency")}</div>'
            f'<div class="meta">{esc(caption)}</div><ul>{items}</ul></div>')
    n = len(r["opinions"])
    if r["agree"] == n:
        st.caption(f"Second opinion: {'the model agrees' if n == 1 else f'all {n} models agree'}.")
    else:
        others = ", ".join(f"{name} says {ops.URGENCY[o]}" for name, o in r["opinions"].items() if o != u)
        st.caption(f"Second opinion: {r['agree']} of {n} agree. {others}. The written rules decide.")
    if r["proof"]:
        with st.expander("How this was decided"):
            for step in r["proof"]:
                st.markdown(step)


def bed_card(title, lines, color):
    """`lines` are HTML."""
    st.html(f'<div class="block bed" style="border-left-color:{color}"><b>{esc(title)}</b><br>'
            + "<br>".join(lines) + "</div>")


def case_card(inc, *lines):
    """Bordered card for one incident with its urgency as word and border. Returns the container."""
    box = st.container(border=True, key=f"case-u{inc['urgency']}-{inc['id']}")
    box.html(f"<b>#{inc['id']}</b> &nbsp;{urgency_text(inc['urgency'], ' urgency')}&nbsp; <b>{esc(inc['scene'])}</b>"
             f"<br>Status: {esc(inc['status'])}"
             + "".join(f'<br><span class="meta">{esc(x)}</span>' for x in lines))
    return box


def table(rows, empty="Nothing to show."):
    """Read-only table from a list of dicts. A column named Urgency or ending in 'rating' holds 0-2."""
    if not rows:
        st.caption(empty)
        return
    def cell(col, v):
        if col == "Urgency" or col.endswith("rating"):
            return f"<td>{urgency_text(v)}</td>"
        return f'<td class="{"wrap" if col in ("Step", "Event", "Status") else ""}">{esc("-" if v is None else v)}</td>'
    head = "".join(f"<th>{esc(c)}</th>" for c in rows[0])
    body = "".join("<tr>" + "".join(cell(c, v) for c, v in r.items()) + "</tr>" for r in rows)
    st.html(f'<div class="tbl"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')


def timeline(inc):
    """Who did each step of an incident, and when."""
    table([{"Time": x["time"], "Step": x["step"],
            "By": x["by"]} for x in inc["timeline"]])


def timeline_toggle(inc, where):
    if st.toggle("Show timeline", key=f"tl_{where}_{inc['id']}"):
        timeline(inc)


# ------------------------------------------------------------------ map
def city_map(paths=(), extra_points=None, centers=None, labels=None, incidents=(), height=520):
    """Road map of the city.

    paths     : list of dicts {path, color, name, dash} for routes
    labels    : {node: text} to replace a node's label (live beds / ambulances)
    incidents : list of dicts {node, urgency, text} drawn in the colour of their urgency
    """
    labels = labels or {}
    fig = go.Figure()
    for a, b, w in city.EDGES:
        (x1, y1), (x2, y2) = city.coords(a), city.coords(b)
        fig.add_trace(go.Scatter(x=[x1, x2], y=[y1, y2], mode="lines",
                                 line=dict(color="#d1d5db", width=1), hoverinfo="skip", showlegend=False))
        fig.add_annotation(x=(x1 + x2) / 2, y=(y1 + y2) / 2, text=str(w), showarrow=False,
                           font=dict(size=9, color="#9ca3af"))
    if extra_points is not None:
        fig.add_trace(go.Scatter(x=extra_points["x_km"], y=extra_points["y_km"], mode="markers",
                                 marker=dict(size=4, color=extra_points["cluster"], colorscale=[[0, "#93c5fd"], [1, "#1e3a5f"]], opacity=0.6),
                                 name="Past incidents"))
    for p in paths:
        xs = [city.coords(n)[0] for n in p["path"]]
        ys = [city.coords(n)[1] for n in p["path"]]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=p.get("name", "Route"),
                                 line=dict(color=p["color"], width=5, dash=p.get("dash") or "solid")))
    for kind, col in KIND_COLOR.items():
        names = city.nodes_of_kind(kind)
        fig.add_trace(go.Scatter(
            x=[city.coords(n)[0] for n in names], y=[city.coords(n)[1] for n in names],
            mode="markers+text", text=[labels.get(n, n) for n in names], textposition="top center",
            textfont=dict(size=10), hoverinfo="text", hovertext=names, cliponaxis=False,
            marker=dict(size=13 if kind != "area" else 9, color=col,
                        symbol={"hospital": "cross", "station": "square", "area": "circle"}[kind]),
            name={"hospital": "Hospital", "station": "Ambulance station", "area": "Area"}[kind]))
    if incidents:
        fig.add_trace(go.Scatter(
            x=[city.coords(i["node"])[0] for i in incidents], y=[city.coords(i["node"])[1] for i in incidents],
            mode="markers+text", name="Emergency", hoverinfo="text", hovertext=[i["text"] for i in incidents],
            text=[i["label"] for i in incidents], textposition="bottom center",
            textfont=dict(size=12, color=[URGENCY_COLOR[i["urgency"]] for i in incidents]),
            marker=dict(size=20, color=[URGENCY_COLOR[i["urgency"]] for i in incidents],
                        line=dict(width=3, color="white"))))
    if centers is not None:
        fig.add_trace(go.Scatter(x=centers[:, 0], y=centers[:, 1], mode="markers",
                                 marker=dict(size=16, color="#1e3a5f", symbol="diamond", line=dict(width=1, color="white")),
                                 name="Suggested station"))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis=dict(title="km", scaleanchor="y"), yaxis=dict(title="km"),
                      legend=dict(orientation="h", y=-0.12), uirevision="keep")
    return fig


def live_labels(S):
    """Map labels that show how many ambulances / beds are free right now."""
    out = {}
    for name in city.nodes_of_kind("station"):
        free, total = ops.station_free_counts(S, name)
        out[name] = f"{name}<br>{free}/{total} ambulances free"
    for h in ops.HOSPITALS:
        free, total, _ = ops.hospital_free_counts(S, h)
        out[h] = f"{h}<br>{free}/{total} beds free"
    return out


def planned_layer(path):
    return dict(path=path, color="#60a5fa", name="Planned route", dash="dot")


def route_layers(inc):
    """Map layer for the leg the ambulance is on right now. Empty if no ambulance is on the road."""
    if inc["status"] == "En route to scene":
        return [dict(path=inc["scene_route"], color="#2563eb", name=f"#{inc['id']} to scene")]
    if inc["status"] == "Transporting":
        return [dict(path=inc["hospital_route"], color="#1e3a5f", name=f"#{inc['id']} to hospital", dash="dash")]
    return []


def live_map(S, extra_layers=(), key="live_map"):
    """The map with every open emergency that is still at its scene, and every ambulance on the road."""
    at_scene = ops.queue(S, ops.AWAITING, "En route to scene")
    marks = [{"node": i["scene"], "urgency": i["urgency"], "label": f"#{i['id']} {ops.URGENCY[i['urgency']]}",
              "text": f"#{i['id']} at {i['scene']}: {i['status']}"} for i in at_scene]
    layers = [layer for i in ops.queue(S, *ops.ACTIVE_STATUSES) for layer in route_layers(i)]
    st.plotly_chart(city_map(paths=layers + list(extra_layers), labels=live_labels(S), incidents=marks, height=560),
                    width="stretch", key=key)
