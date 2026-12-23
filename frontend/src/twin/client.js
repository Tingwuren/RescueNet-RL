// Connection to the shared twin.  Streams over WebSocket and falls back to polling when a proxy blocks it.
import { rescueApiBase } from "../utils/runtimeEndpoints";

export class TwinClient {
  constructor(key, handlers) {
    this.key = key;
    this.handlers = handlers;
    this.focus = null;
    this.failures = 0;
    this.pending = new Map();
    this.closed = false;
    this.#open();
  }

  get base() {
    return new URL(`${rescueApiBase}/twin`, window.location.href);
  }

  #open() {
    if (this.closed) return;
    this.handlers.status?.(this.failures ? "retry" : "connecting");
    const url = `${this.base.href.replace(/^http/, "ws")}/ws/${encodeURIComponent(this.key)}`;
    const socket = new WebSocket(url);
    this.socket = socket;
    let opened = false;
    socket.onmessage = (event) => {
      const message = JSON.parse(event.data);
      if (!opened) {
        opened = true;
        this.failures = 0;
        this.handlers.status?.("live");
        if (this.focus) this.send({ cmd: "focus", id: this.focus });
      }
      this.#dispatch(message);
    };
    socket.onclose = () => {
      this.pending.forEach(({ reject }) => reject(new Error("连接已断开")));
      this.pending.clear();
      if (this.closed || this.fatal) return;
      this.failures += 1;
      if (this.failures >= 3 && !opened) this.#poll();
      else this.timer = setTimeout(() => this.#open(), Math.min(800 * 2 ** this.failures, 8000));
      this.handlers.status?.("retry");
    };
  }

  #dispatch(message) {
    if (message.type === "ack") {
      const waiting = this.pending.get(message.ref);
      this.pending.delete(message.ref);
      if (message.error) (waiting ? waiting.reject : this.handlers.error)?.(new Error(message.error));
      else waiting?.resolve(message.result);
      return;
    }
    if (message.type === "error") {
      this.fatal = true;
      this.handlers.error?.(new Error(message.text));
      this.handlers.status?.("failed");
      return;
    }
    this.handlers[message.type]?.(message);
  }

  async #poll() {
    this.polling = true;
    this.handlers.status?.("polling");
    const root = `${this.base.href}/worlds/${encodeURIComponent(this.key)}`;
    try {
      this.handlers.scene?.(await (await fetch(`${root}/scene`)).json());
    } catch {
      this.handlers.status?.("retry");
    }
    while (!this.closed) {
      try {
        const reply = await fetch(`${root}?focus=${encodeURIComponent(this.focus || "UAV-01")}`);
        if (!reply.ok) throw new Error(String(reply.status));
        const { state, users, field, depth } = await reply.json();
        this.handlers.status?.("polling");
        this.handlers.hazard?.(depth);
        this.handlers.field?.(field);
        this.handlers.users?.(users);
        this.handlers.state?.(state);
      } catch {
        this.handlers.status?.("retry");
      }
      await new Promise((resolve) => { this.timer = setTimeout(resolve, 1000); });
    }
  }

  send(message) {
    if (this.socket?.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify(message));
  }

  setFocus(id) {
    this.focus = id;
    this.send({ cmd: "focus", id });
  }

  async command(cmd, args = {}) {
    if (this.polling) {
      const reply = await fetch(`${this.base.href}/worlds/${encodeURIComponent(this.key)}/command`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ cmd, args }) });
      const body = await reply.json();
      if (!reply.ok) throw new Error(body.detail || "指令失败");
      return body.result;
    }
    if (this.socket?.readyState !== WebSocket.OPEN) throw new Error("尚未连接到孪生引擎");
    this.counter = (this.counter || 0) + 1;
    const ref = this.counter;
    return new Promise((resolve, reject) => {
      this.pending.set(ref, { resolve, reject });
      this.send({ ...args, cmd, ref });
      setTimeout(() => { if (this.pending.delete(ref)) reject(new Error("指令超时")); }, 15000);
    });
  }

  close() {
    this.closed = true;
    clearTimeout(this.timer);
    this.socket?.close();
  }
}
