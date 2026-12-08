"""Optional X11 placement for the native demo viewers; no extra Python dependency."""

from __future__ import annotations

import ctypes as ct
import ctypes.util
import os
import time


def tile_windows(
  pids: dict[str, int], width: int = 830, height: int = 900
) -> list[dict]:
  """Tile only windows belonging to these child PIDs, with the first one focused.

  X11 is optional: other desktops retain the native windows for manual placement.
  The ctypes structures below are Xlib's ClientMessage wire format, not a viewer API.
  """
  library = ctypes.util.find_library("X11")
  if not os.environ.get("DISPLAY") or library is None:
    return []
  x = ct.CDLL(library)
  window, display_type = ct.c_ulong, ct.c_void_p
  x.XOpenDisplay.argtypes = [ct.c_char_p]
  x.XOpenDisplay.restype = display_type
  x.XDefaultRootWindow.argtypes = [display_type]
  x.XDefaultRootWindow.restype = window
  x.XDefaultScreen.argtypes = [display_type]
  x.XDisplayWidth.argtypes = [display_type, ct.c_int]
  x.XDisplayHeight.argtypes = [display_type, ct.c_int]
  x.XInternAtom.argtypes = [display_type, ct.c_char_p, ct.c_int]
  x.XInternAtom.restype = window
  x.XQueryTree.argtypes = [
    display_type,
    window,
    ct.POINTER(window),
    ct.POINTER(window),
    ct.POINTER(ct.POINTER(window)),
    ct.POINTER(ct.c_uint),
  ]
  x.XGetWindowProperty.argtypes = [
    display_type,
    window,
    window,
    ct.c_long,
    ct.c_long,
    ct.c_int,
    window,
    ct.POINTER(window),
    ct.POINTER(ct.c_int),
    ct.POINTER(window),
    ct.POINTER(window),
    ct.POINTER(ct.POINTER(ct.c_ubyte)),
  ]
  x.XMoveResizeWindow.argtypes = [
    display_type,
    window,
    ct.c_int,
    ct.c_int,
    ct.c_uint,
    ct.c_uint,
  ]
  x.XStoreName.argtypes = [display_type, window, ct.c_char_p]
  x.XFlush.argtypes = [display_type]
  x.XFree.argtypes = [ct.c_void_p]
  x.XCloseDisplay.argtypes = [display_type]
  display = x.XOpenDisplay(None)
  if not display:
    return []

  def children(parent: int) -> list[int]:
    root, owner, count = window(), window(), ct.c_uint()
    values = ct.POINTER(window)()
    if not x.XQueryTree(
      display,
      parent,
      ct.byref(root),
      ct.byref(owner),
      ct.byref(values),
      ct.byref(count),
    ):
      return []
    result = [int(values[i]) for i in range(count.value)]
    if values:
      x.XFree(values)
    return result

  def pid(client: int, atom: int) -> int | None:
    actual, count, remaining = window(), window(), window()
    fmt = ct.c_int()
    data = ct.POINTER(ct.c_ubyte)()
    status = x.XGetWindowProperty(
      display,
      client,
      atom,
      0,
      1,
      0,
      0,
      ct.byref(actual),
      ct.byref(fmt),
      ct.byref(count),
      ct.byref(remaining),
      ct.byref(data),
    )
    result = (
      int(ct.cast(data, ct.POINTER(ct.c_ulong))[0])
      if status == 0 and count.value and fmt.value == 32
      else None
    )
    if data:
      x.XFree(data)
    return result

  class Data(ct.Union):
    _fields_ = [("b", ct.c_char * 20), ("s", ct.c_short * 10), ("l", ct.c_long * 5)]

  class Message(ct.Structure):
    _fields_ = [
      ("type", ct.c_int),
      ("serial", ct.c_ulong),
      ("send_event", ct.c_int),
      ("display", display_type),
      ("window", window),
      ("message_type", window),
      ("format", ct.c_int),
      ("data", Data),
    ]

  class Event(ct.Union):
    _fields_ = [("xclient", Message), ("pad", ct.c_long * 24)]

  x.XSendEvent.argtypes = [display_type, window, ct.c_int, ct.c_long, ct.POINTER(Event)]
  try:
    root = x.XDefaultRootWindow(display)
    atom = x.XInternAtom(display, b"_NET_WM_PID", 0)
    deadline = time.monotonic() + 2.0
    found = {}
    while time.monotonic() < deadline:
      clients = children(root)
      clients += [child for parent in clients.copy() for child in children(parent)]
      for client in clients:
        owner = pid(client, atom)
        if owner in pids.values():
          found[owner] = client
      if len(found) == len(pids):
        break
      time.sleep(0.05)
    screen = x.XDefaultScreen(display)
    screen_width = x.XDisplayWidth(display, screen)
    screen_height = x.XDisplayHeight(display, screen)
    stride = screen_width // len(pids)
    width, height = min(width, max(240, stride - 24)), min(height, screen_height)
    records = []
    for i, (name, owner) in enumerate(pids.items()):
      if owner not in found:
        continue
      client = found[owner]
      x.XStoreName(display, client, f"Gait demo - {name}".encode())
      x.XMoveResizeWindow(
        display,
        client,
        i * stride,
        max(0, (screen_height - height) // 2),
        width,
        height,
      )
      records.append({"command": name, "pid": owner, "window": client})
    active = x.XInternAtom(display, b"_NET_ACTIVE_WINDOW", 0)
    for record in records[1:] + records[:1]:
      event = Event()
      event.xclient.type, event.xclient.display = 33, display
      event.xclient.window, event.xclient.message_type = record["window"], active
      event.xclient.format, event.xclient.data.l[0] = 32, 2
      x.XSendEvent(display, root, 0, (1 << 20) | (1 << 19), ct.byref(event))
    x.XFlush(display)
    return records
  finally:
    x.XCloseDisplay(display)
