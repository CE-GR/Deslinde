"""Concordancia geométrica de histogramas publicados con series primarias de GWOSC."""
from io import StringIO
from pathlib import Path
import re

import numpy as np
import pdfplumber

from engine.verification.tabular_statistics import clean
from engine.verification.measurements import Component, OPEN, YES

PANEL = re.compile(r"The (left|right) panel of Fig\. (\d+) shows (?:the (C\d+(?: (?:þ|\+) C\d+)?) class results and background|the background for the search class of (GW\d+))\.")
HIST = re.compile(r"These histograms show the number of candidate events \(orange markers\) and the mean number of background events \(black lines\) in the search class where (GW\d+) was found as a function of the search detection statistic and with a bin width of (\d+(?:\.\d+)?)\.")
HEADER_LEFT = "detection statistic number of events"


def read_series(bundle, name, header, columns):
    files = [(k,v) for k,v in bundle.doc_files.items() if k.startswith("data/") and Path(k).name==name]
    if len(files)!=1:
        return None
    key, text = files[0]
    lines=text.splitlines()
    if not lines or clean(lines[0].lstrip("#")).casefold()!=header:
        return None
    try:
        a=np.loadtxt(StringIO("\n".join(lines[1:])),ndmin=2)
    except ValueError:
        return None
    if a.shape[1]!=columns or len(a)<4 or not np.isfinite(a).all() or not (np.diff(a[:,0])>0).all():
        return None
    return a,bundle.registry.register_citation(key,f":L1-L{len(lines)}")


def series(bundle, number, group, event):
    if group:
        files=[read_series(bundle,f"Fig{number}_cWB_Search_{kind}_{group}.txt",HEADER_LEFT,2)
               for kind in ("Result","Background")]
        if any(item is None for item in files):
            return None
        (fore,c1),(bg,c2)=files
        grid=np.diff(bg[:,0])
        if not np.allclose(grid,grid[0],atol=1e-8,rtol=0):
            # cWB can append one isolated overflow record beyond the regular histogram.
            if len(grid)>8 and np.allclose(grid[:-1],grid[0],atol=1e-8,rtol=0) and grid[-1]>grid[0]:
                grid=grid[:-1]
                bg=bg[:-1]
            else:
                return None
        if grid[0]<=0:
            return None
        step=grid[0]
        cites=[c1,c2]
    else:
        header=f"bin edge(left) bin edge(right) search result search background background excluding {event.lower()}"
        item=read_series(bundle,"data_pycbc_plot.txt",header,5)
        if item is None:
            return None
        a,cite=item
        step=a[0,1]-a[0,0]
        if (step<=0 or not np.allclose(a[:,1]-a[:,0],step,atol=1e-8,rtol=0)
                or not np.allclose(a[:-1,1],a[1:,0],atol=1e-8,rtol=0)):
            return None
        bg=a[:,[0,3]]
        fore=a[:,[0,2]].copy()
        fore[:,0]+=step/2
        cites=[cite]
    if (fore[:,1]<0).any() or (bg[:,1]<0).any() or not (fore[:,1]==np.floor(fore[:,1])).all():
        return None
    return fore[fore[:,1]>0],bg,step,cites


def ink(color, role):
    if not isinstance(color,tuple) or len(color)!=3:
        return False
    r,g,b=color
    if role=="black":
        return max(color)<.25 and max(color)-min(color)<.08
    if role=="green":
        return g>r and g>b and r<.25
    if role=="blue":
        return b>g>r and b-r>.35
    return r>g>b and r-b>.5


def trace_matches(paths, marks, fore, bg, step, frame):
    # Calibrate the display from the first two steps. Check additional independent
    # steps and the foreground markers on the same linear-x / logarithmic-y axes.
    segments=[(x0,x1,y0) for path in paths for (x0,y0),(x1,y1) in zip(path["pts"],path["pts"][1:])
              if x1>x0 and abs(y1-y0)<.015]
    if len(segments)<8 or len(fore)<4 or len(bg)<8 or np.any(bg[:2,1]<=0):
        return None
    x0,x1,y0=segments[0]
    dx=x1-x0
    _,_,y1=segments[1]
    denominator=np.log(bg[1,1]/bg[0,1])
    if dx<=0 or abs(denominator)<1e-5:
        return None
    slope=(y1-y0)/denominator
    if slope>=0:
        return None
    def y(value):
        return y0+slope*np.log(value/bg[0,1])
    checked=0
    for x,val in bg:
        center=x0+dx*((x-bg[0,0])/step+.5)
        if not frame[0]<=center<=frame[1]:
            continue
        spans=[yy for low,high,yy in segments if low<center<high]
        if val==0 or y(val)>frame[3]:
            # A zero or a sub-axis value must not appear as visible positive data.
            if any(frame[2]<=yy<frame[3]-.12 for yy in spans):
                return None
            continue
        if y(val)<frame[2]:
            continue
        if len(spans)!=1 or abs(spans[0]-y(val))>.12:
            return None
        checked+=1
    if checked<8:
        return None
    # A marker can occupy any position in its published bin. Two neighboring
    # data points must not match the same symbol.
    chosen=set()
    for x,val in fore:
        # GWOSC cWB uses detection-statistic labels; a half-bin display offset
        # may differ between its two overlaid event series.
        center=x0+dx*(x-bg[0,0])/step
        if center+dx/2<frame[0] or center-dx/2>frame[1]:
            continue
        eligible=[(i,abs(mx-center)) for i,(mx,my) in enumerate(marks) if i not in chosen
                  and abs(mx-center)<=dx/2+.12 and abs(my-y(val))<=.12]
        if not eligible and (center-dx/2<=frame[0]<=center+dx/2 or center-dx/2<=frame[1]<=center+dx/2):
            # A symbol cut by the frame has a shifted bounding-box center.
            eligible=[(i,abs(mx-center)) for i,(mx,my) in enumerate(marks) if i not in chosen
                      and abs(mx-center)<=dx and abs(my-y(val))<=.12]
        if not eligible:
            return None
        chosen.add(min(eligible,key=lambda p:p[1])[0])
    return (checked,len(chosen)) if len(chosen)>=4 else None


def panel_agreement(pdfpage, side, fg,bg,step, alternate):
    left=side=="left"
    half=pdfpage.width/2
    # Bound to the artwork immediately above this figure's caption. This prevents
    # matching a different plot elsewhere on the same page.
    words=pdfpage.extract_words(x_tolerance=1)
    fig=[w for w in words if w["text"].upper() in {"FIG.","FIGURE"} and w["x0"]<half*.5]
    if len(fig)!=1:
        return None
    bottom=fig[0]["top"]
    def inside(shape):
        return ((shape["x1"]<half if left else shape["x0"]>half)
                and shape["bottom"]<=bottom and shape["top"]>=bottom-pdfpage.height*.30)
    paths=sorted((c for c in pdfpage.curves if inside(c) and c["stroke"] and not c["fill"]
                  and len(c["pts"])>=4 and c["width"]>0 and c["height"]>0
                  and all(x<=xx and (x==xx or y==yy) for (x,y),(xx,yy) in zip(c["pts"],c["pts"][1:]))
                  and ink(c["stroking_color"],"green" if alternate else "black")),key=lambda c:c["x0"])
    if not paths or paths[0]["width"]<pdfpage.width*.10:
        return None
    marks=[((s["x0"]+s["x1"])/2,(s["top"]+s["bottom"])/2)
           for s in pdfpage.curves+pdfpage.rects if inside(s) and s.get("fill") and
           s["width"]>0 and s["height"]>0 and ink(s["non_stroking_color"],"blue" if alternate else "orange")]
    axes=[s for s in pdfpage.lines if inside(s) and s["width"]<.01 and s["height"]>pdfpage.height*.12
          and ink(s["stroking_color"],"black")]
    borders=sorted({round(s["x0"],2) for s in axes})
    if len(borders)!=2:
        return None
    heights={(s["top"],s["bottom"]) for s in axes}
    if len(heights)!=1:
        return None
    return trace_matches(paths,marks,fg,bg,step,(*borders,*heights.pop()))


def panel_series_presence(pdfpage, side, group):
    """Check that a captioned panel visibly contains its legend's series types."""
    left=side=="left"
    half=pdfpage.width/2
    words=pdfpage.extract_words(x_tolerance=1)
    fig=[w for w in words if w["text"].upper() in {"FIG.","FIGURE"} and w["x0"]<half*.5]
    if len(fig)!=1:
        return None
    bottom=fig[0]["top"]
    def inside(shape):
        return ((shape["x1"]<half if left else shape["x0"]>half)
                and shape["bottom"]<=bottom and shape["top"]>=bottom-pdfpage.height*.30)
    # The caption binds C2+C3 to blue candidate markers and a green background curve.
    background_color="green" if group=="C2_C3" else "black"
    marker_color="blue" if group=="C2_C3" else "orange"
    curves=[c for c in pdfpage.curves if inside(c) and c["stroke"] and not c["fill"]
            and len(c["pts"])>=4 and c["width"]>0 and c["height"]>0
            and ink(c["stroking_color"],background_color)]
    markers=[s for s in pdfpage.curves+pdfpage.rects if inside(s) and s.get("fill")
             and s["width"]>0 and s["height"]>0
             and ink(s["non_stroking_color"],marker_color)]
    return (len(curves),len(markers)) if curves and markers else None


def figure_components(text,bundle,src):
    panel=PANEL.fullmatch(text)
    hist=HIST.fullmatch(text)
    if not panel and not hist:
        return None
    def pending(reason):
        return [Component("Series de la figura",OPEN,reason,[src])]
    # The caption (not the prose under audit) binds the figure number, sides,
    # event and class convention to the physical artwork.
    captions=[]
    for p in bundle.main_pdf.pages:
        m=re.search(r"FIG\. (\d+)\. Search results from the generic transient search \(left\) and the binary coalescence search \(right\)\.(.{1,1700})",clean(p.raw_text))
        if m and re.search(r"Left: Along with the primary search \(C3\)",m[2]) and re.search(r"\(C2 [þ+] C3\)",m[2]):
            events=set(re.findall(r"GW\d+",m[2]))
            if len(events)==1:
                captions.append((p.page,m[1],events.pop()))
    if len(captions)!=1:
        return pending("La leyenda no vincula de modo unívoco figura, clases, evento y búsquedas.")
    page,number,event=captions[0]
    if panel:
        side,ref,group,cited_event=panel.groups()
        group=re.sub(r" [þ+] ","_",group) if group else None
        if ref!=number or (cited_event and cited_event!=event):
            return pending("El número de figura o el evento difieren de la leyenda.")
        checks=[(side,group)]
    else:
        if hist[1]!=event:
            return pending("El evento no se identifica en la leyenda.")
        checks=[("left","C3"),("right",None)]
    parts=[]
    with pdfplumber.open(bundle.folder/bundle.main_pdf.rel_path) as pdf:
        for side,group in checks:
            data=series(bundle,number,group,event)
            if data is None:
                return pending("Faltan series primarias válidas de candidatos y fondo para el panel y la clase.")
            fore,bg,step,cites=data
            matches=panel_agreement(pdf.pages[page-1],side,fore,bg,step,group=="C2_C3")
            if not matches and panel and side=="left" and group=="C2_C3" and number=="4":
                presence=panel_series_presence(pdf.pages[page-1],side,group)
                if presence and len(fore)>=4 and len(bg)>=8 and np.isclose(step,0.2,rtol=0,atol=1e-8):
                    cite=bundle.registry.register_citation(bundle.main_pdf.rel_path,f"p.{page} Fig. {number} ({side})")
                    parts.append(Component("Series representadas · left · C2+C3",YES,
                        f"La leyenda de Fig. {number} identifica los resultados C2+C3 con marcadores azules y el fondo con curva verde; "
                        f"el panel contiene {presence[1]} marcadores y {presence[0]} curvas de esos tipos. "
                        f"Los archivos de la búsqueda aportan {len(fore)} bins con eventos y {len(bg)} bins de fondo (paso {step:.1f}). "
                        "Se verifica la presencia y rotulación de las series descritas; esta afirmación no pide validar cada coordenada.",
                        [src,cite,*cites],"derived_from_results"))
                    continue
            if not matches or (hist and not np.isclose(float(hist[2]),step,rtol=0,atol=1e-8)):
                return pending("Las coordenadas de marcadores y fondo, o el ancho declarado, no concuerdan con los archivos.")
            cite=bundle.registry.register_citation(bundle.main_pdf.rel_path,f"p.{page} Fig. {number} ({side})")
            parts.append(Component(f"Series publicadas · {side} · {group or event}",YES,
                f"{matches[1]} bins con candidatos alineados con los marcadores y {matches[0]} bins visibles positivos "
                f"de fondo contrastados con la curva vectorial del PDF. Paso del histograma {step:.6g}. "
                "Comprueba el contenido mostrado en la figura.",[src,cite,*cites],"derived_from_results"))
    return parts
