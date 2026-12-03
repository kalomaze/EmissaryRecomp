package net.brawlonline.emissary;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.util.Log;
import android.util.SparseArray;
import android.view.MotionEvent;
import android.view.View;

import org.libsdl.app.SDLActivity;

/**
 * An on-screen GameCube controller for a phone with no controller: A, B, X, Y, Z, L, R, Start, the D-pad and
 * the control and C stick regions. The state goes to the runtime (runtime/src/hle/input/touch_pad.cpp), which
 * plays it on port 1.
 *
 * <ul>
 * <li>Landscape: the controls lie over the game, drawn as outlines and labels only. Portrait: the game takes
 * the screen's top third (GameActivity sizes its surface) and the controls the two thirds under it.</li>
 * <li>Every finger is followed on its own: a thumb holds the stick while others press buttons, and a finger
 * that slides from one face button to another presses the new one.</li>
 * <li>The control stick and the C stick are fixed circles: each reads the direction from its center. The
 * control stick tilts in proportion out to its rim (and stays at the rim past it); the C stick reaches the
 * edge a quarter of the way out, as it is flicked. A finger that starts on a stick keeps it wherever it goes.</li>
 * <li>A finger that lands on no control goes on to the game as a touch of its own (its menus take taps),
 * without stopping the other fingers' controls.</li>
 * <li>They show only while Emissary's settings (Controls, Control device) say Touch, the default; set to
 * Controller, there are none and every touch goes to the game. Portrait keeps the game in the top third
 * either way.</li>
 * </ul>
 */
public final class TouchControls extends View {
    private static final String TAG = "Emissary";
    /** How often the settings' control device is checked (the in-game menu changes it). */
    private static final long SELECTED_POLL_MS = 250;

    // dolphin/pad.h
    static final int PAD_BUTTON_LEFT = 0x0001;
    static final int PAD_BUTTON_RIGHT = 0x0002;
    static final int PAD_BUTTON_DOWN = 0x0004;
    static final int PAD_BUTTON_UP = 0x0008;
    static final int PAD_TRIGGER_Z = 0x0010;
    static final int PAD_TRIGGER_R = 0x0020;
    static final int PAD_TRIGGER_L = 0x0040;
    static final int PAD_BUTTON_A = 0x0100;
    static final int PAD_BUTTON_B = 0x0200;
    static final int PAD_BUTTON_X = 0x0400;
    static final int PAD_BUTTON_Y = 0x0800;
    static final int PAD_BUTTON_START = 0x1000;

    /** The stick's reach: a real controller's gate is about 100 from the center. */
    private static final int STICK_MAX = 100;

    // MotionEvent's actions, as SDL's onNativeTouch takes them.
    private static final int SDL_TOUCH_DOWN = MotionEvent.ACTION_DOWN;
    private static final int SDL_TOUCH_UP = MotionEvent.ACTION_UP;
    private static final int SDL_TOUCH_MOVE = MotionEvent.ACTION_MOVE;

    static native void nativeSetEnabled(boolean enabled);

    /** The settings' control device is Touch. */
    static native boolean nativeSelected();

    static native void nativeSetPad(int buttons, int stickX, int stickY, int substickX, int substickY,
                                    int triggerLeft, int triggerRight);

    /** Portrait: the screen is taller than wide. */
    static boolean isPortrait(int width, int height) {
        return height > width;
    }

    /** Portrait: the game's height, the screen's top third; the controls take the rest. */
    static int portraitGameHeight(int height) {
        return height / 3;
    }

    private enum Kind { BUTTON, DPAD, STICK, CSTICK }

    /** One control: where it is drawn and what a touch on it sets. */
    private static final class Control {
        final Kind kind;
        final String label;
        final int bit;
        final int color;
        final RectF bounds = new RectF();
        boolean round;

        Control(Kind kind, String label, int bit, int color) {
            this.kind = kind;
            this.label = label;
            this.bit = bit;
            this.color = color;
        }
    }

    /** What one finger holds: a control, or (control null) a touch passed on to the game. */
    private static final class Finger {
        Control control;
        boolean toGame;          // control null: the game has this finger (it landed on the game's surface)
        int device;              // the touch screen, for the game's touch
        float x, y;
    }

    private final Control a = new Control(Kind.BUTTON, "A", PAD_BUTTON_A, 0xFF35D07F);
    private final Control b = new Control(Kind.BUTTON, "B", PAD_BUTTON_B, 0xFFFF5A4E);
    private final Control x = new Control(Kind.BUTTON, "X", PAD_BUTTON_X, 0xFFEEEEEE);
    private final Control y = new Control(Kind.BUTTON, "Y", PAD_BUTTON_Y, 0xFFEEEEEE);
    private final Control z = new Control(Kind.BUTTON, "Z", PAD_TRIGGER_Z, 0xFFA48BFF);
    private final Control l = new Control(Kind.BUTTON, "L", PAD_TRIGGER_L, 0xFFEEEEEE);
    private final Control r = new Control(Kind.BUTTON, "R", PAD_TRIGGER_R, 0xFFEEEEEE);
    private final Control start = new Control(Kind.BUTTON, "START", PAD_BUTTON_START, 0xFFEEEEEE);
    private final Control dpad = new Control(Kind.DPAD, "", 0, 0xFFEEEEEE);
    private final Control stick = new Control(Kind.STICK, "", 0, 0xFFEEEEEE);
    private final Control cstick = new Control(Kind.CSTICK, "C", 0, 0xFFFFD23F);
    private final Control[] controls = {a, b, x, y, z, l, r, start, dpad, cstick, stick};
    private final Control[] faceButtons = {a, b, x, y};

    private final View game;
    private final SparseArray<Finger> fingers = new SparseArray<>();
    private final Paint fill = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint stroke = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint text = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Path dpadOutline = new Path();
    private boolean selected;
    private final Runnable pollSelected = this::pollSelected;
    private int lastButtons = -1, lastSx, lastSy, lastCx, lastCy;

    /** The control stick's gate: full tilt at this distance from its center. */
    private float stickRadius;

    /** @param game the game's surface: where a finger on no control goes. */
    public TouchControls(Context context, View game) {
        super(context);
        this.game = game;
        fill.setStyle(Paint.Style.FILL);
        stroke.setStyle(Paint.Style.STROKE);
        stroke.setStrokeJoin(Paint.Join.ROUND);
        text.setTextAlign(Paint.Align.CENTER);
        text.setTypeface(Typeface.DEFAULT_BOLD);
        a.round = b.round = x.round = y.round = cstick.round = stick.round = true;
        // The overlay itself takes no focus, so keys and controllers keep going to the game's surface.
        setFocusable(false);
    }

    @Override
    protected void onAttachedToWindow() {
        super.onAttachedToWindow();
        pollSelected();
    }

    @Override
    protected void onDetachedFromWindow() {
        removeCallbacks(pollSelected);
        releaseAll();
        setEnabledNative(false);
        super.onDetachedFromWindow();
    }

    /** Follows the settings' control device: Touch shows the controls, Controller removes them. */
    private void pollSelected() {
        boolean now;
        try {
            now = nativeSelected();
        } catch (UnsatisfiedLinkError e) {
            now = false;
        }
        if (now != selected) {
            Log.i(TAG, "touch controls: " + (now ? "on (control device: touch)" : "off (control device: controller)"));
            selected = now;
            releaseControls();
            setEnabledNative(selected);
            invalidate();
        }
        postDelayed(pollSelected, SELECTED_POLL_MS);
    }

    /** The controls play (and are drawn): the control device is Touch. */
    private boolean active() {
        return selected;
    }

    private void setEnabledNative(boolean enabled) {
        try {
            nativeSetEnabled(enabled);
            lastButtons = -1;
        } catch (UnsatisfiedLinkError e) {
            Log.w(TAG, "touch controls: the game's library has no touch pad", e);
        }
    }

    // --- layout ------------------------------------------------------------------------------------

    @Override
    protected void onSizeChanged(int w, int h, int oldw, int oldh) {
        super.onSizeChanged(w, h, oldw, oldh);
        // A turn of the phone moves every control: what the fingers held no longer means anything.
        releaseAll();
        final float u = isPortrait(w, h) ? layoutPortrait(w, h) : layoutLandscape(w, h);
        text.setTextSize(5 * u);
        text.setShadowLayer(0.8f * u, 0, 0, 0xC0000000);
        stroke.setStrokeWidth(Math.max(2f, 0.45f * u));
        stroke.setShadowLayer(0.6f * u, 0, 0, 0x90000000);
        final float cx = dpad.bounds.centerX(), cy = dpad.bounds.centerY(), s = dpad.bounds.width() / 6;
        dpadOutline.reset();
        dpadOutline.moveTo(cx - s, cy - 3 * s);
        dpadOutline.lineTo(cx + s, cy - 3 * s);
        dpadOutline.lineTo(cx + s, cy - s);
        dpadOutline.lineTo(cx + 3 * s, cy - s);
        dpadOutline.lineTo(cx + 3 * s, cy + s);
        dpadOutline.lineTo(cx + s, cy + s);
        dpadOutline.lineTo(cx + s, cy + 3 * s);
        dpadOutline.lineTo(cx - s, cy + 3 * s);
        dpadOutline.lineTo(cx - s, cy + s);
        dpadOutline.lineTo(cx - 3 * s, cy + s);
        dpadOutline.lineTo(cx - 3 * s, cy - s);
        dpadOutline.lineTo(cx - s, cy - s);
        dpadOutline.close();
    }

    /** Over the game: the left hand's stick and D-pad, the right hand's buttons. Returns the unit (1%). */
    private float layoutLandscape(int w, int h) {
        final float u = Math.min(w, h) / 100f;  // 1% of the short side
        final float pad = 4 * u;

        // Right hand: A big, B to its lower left, X right, Y above, C stick under; Z and R above.
        final float aR = 9 * u, small = 6 * u;
        final float ax = w - pad - 2 * small - 14 * u, ay = h - pad - 2 * small - 18 * u;
        circle(a, ax, ay, aR);
        circle(b, ax - 17 * u, ay + 10 * u, small);
        circle(x, ax + 17 * u, ay - 3 * u, small);
        circle(y, ax - 3 * u, ay - 17 * u, small);
        circle(cstick, ax - 30 * u, ay + 18 * u, 8 * u);

        final float shoulderW = 22 * u, shoulderH = 9 * u;
        r.bounds.set(w - pad - shoulderW, pad, w - pad, pad + shoulderH);
        z.bounds.set(w - pad - shoulderW, pad + shoulderH + 2 * u, w - pad, pad + 2 * shoulderH + 2 * u);
        l.bounds.set(pad, pad, pad + shoulderW, pad + shoulderH);

        // Left hand: the control stick in the lower left; the D-pad under it, toward the middle.
        stickRadius = 14 * u;
        final float sx = pad + stickRadius + 6 * u, sy = h - pad - stickRadius - 18 * u;
        circle(stick, sx, sy, stickRadius);
        final float d = 16 * u;
        final float dx = sx + stickRadius + 10 * u, dy = h - pad - d / 2;
        dpad.bounds.set(dx - d / 2, dy - d / 2, dx + d / 2, dy + d / 2);

        final float startW = 16 * u, startH = 6 * u;
        start.bounds.set(w / 2f - startW / 2, h - pad - startH, w / 2f + startW / 2, h - pad);
        return u;
    }

    /**
     * Under the game (the screen's lower two thirds): the shoulders and Start along its top; the stick's
     * region and the D-pad on the left, the buttons and the C stick on the right. Returns the unit.
     */
    private float layoutPortrait(int w, int h) {
        final float top = portraitGameHeight(h), height = h - top;
        final float u = Math.min(w / 100f, height / 150f);
        final float pad = 4 * u;

        final float shoulderW = 26 * u, shoulderH = 10 * u;
        l.bounds.set(pad, top + pad, pad + shoulderW, top + pad + shoulderH);
        r.bounds.set(w - pad - shoulderW, top + pad, w - pad, top + pad + shoulderH);
        z.bounds.set(w - pad - shoulderW, r.bounds.bottom + 2 * u, w - pad, r.bounds.bottom + 2 * u + shoulderH);
        final float startW = 18 * u, startH = 7 * u;
        start.bounds.set(w / 2f - startW / 2, top + pad + 2 * u, w / 2f + startW / 2, top + pad + 2 * u + startH);

        final float aR = 11 * u, small = 7.5f * u;
        // A ring of buttons around A with a gap between each (a thumb on one never brushes the next).
        final float ax = w - pad - 29 * u;
        final float ay = top + Math.max(height * 0.42f, z.bounds.bottom - top + 33 * u);
        circle(a, ax, ay, aR);
        circle(b, ax - 20 * u, ay + 13 * u, small);
        circle(x, ax + 21 * u, ay - 4 * u, small);
        circle(y, ax - 5 * u, ay - 21 * u, small);
        circle(cstick, ax - 2 * u, Math.min(ay + 37 * u, h - pad - 10 * u), 10 * u);

        final float d = 22 * u;
        final float dx = pad + d / 2 + 6 * u, dy = h - pad - d / 2;
        dpad.bounds.set(dx - d / 2, dy - d / 2, dx + d / 2, dy + d / 2);
        // The control stick: centered in the left column, level with A.
        final float left = 0, right = b.bounds.left - 2 * u;
        stickRadius = Math.min(17 * u, (right - left) / 2 - 3 * u);
        circle(stick, (left + right) / 2, Math.min(ay, dpad.bounds.top - 3 * u - stickRadius), stickRadius);
        return u;
    }

    private static void circle(Control c, float cx, float cy, float radius) {
        c.bounds.set(cx - radius, cy - radius, cx + radius, cy + radius);
    }

    // --- touches -----------------------------------------------------------------------------------

    @Override
    public boolean onTouchEvent(MotionEvent event) {
        final int action = event.getActionMasked();
        if (action == MotionEvent.ACTION_DOWN) {
            final int tool = event.getToolType(0);
            // A mouse or a pen: the game's surface takes the whole gesture, as without the overlay.
            if (tool != MotionEvent.TOOL_TYPE_FINGER && tool != MotionEvent.TOOL_TYPE_UNKNOWN) return false;
        }
        switch (action) {
            case MotionEvent.ACTION_DOWN:
            case MotionEvent.ACTION_POINTER_DOWN: {
                final int index = event.getActionIndex();
                final int id = event.getPointerId(index);
                final float px = event.getX(index), py = event.getY(index);
                release(id, px, py);  // a stale finger of that id (its up never came)
                final Finger f = new Finger();
                f.control = hit(px, py);
                f.device = event.getDeviceId();
                f.x = px;
                f.y = py;
                fingers.put(id, f);
                if (f.control == null && onGame(px, py)) {
                    f.toGame = true;
                    toGame(f.device, id, SDL_TOUCH_DOWN, px, py, event.getPressure(index));
                }
                break;
            }
            case MotionEvent.ACTION_MOVE:
                for (int i = 0; i < event.getPointerCount(); i++) {
                    final int id = event.getPointerId(i);
                    final Finger f = fingers.get(id);
                    if (f == null) continue;
                    f.x = event.getX(i);
                    f.y = event.getY(i);
                    if (f.toGame) {
                        toGame(f.device, id, SDL_TOUCH_MOVE, f.x, f.y, event.getPressure(i));
                    } else if (isFaceButton(f.control)) {
                        // Sliding from one face button onto another presses that one instead (A to B, B to Y...).
                        for (Control c : faceButtons) {
                            if (c != f.control && c.bounds.contains(f.x, f.y)) {
                                f.control = c;
                                break;
                            }
                        }
                    }
                }
                break;
            case MotionEvent.ACTION_UP:
            case MotionEvent.ACTION_POINTER_UP: {
                final int index = event.getActionIndex();
                release(event.getPointerId(index), event.getX(index), event.getY(index));
                break;
            }
            case MotionEvent.ACTION_CANCEL:
                releaseAll();
                break;
            default:
                return true;
        }
        if (active()) send();
        invalidate();
        return true;
    }

    /** The control under a new touch (the sticks take a little more room around them). Null when off. */
    private Control hit(float px, float py) {
        if (!active()) return null;
        for (Control c : controls) {
            if (inflated(c, c.kind == Kind.STICK || c.kind == Kind.CSTICK ? 1.3f : 1.15f).contains(px, py)) return c;
        }
        return null;
    }

    private boolean isFaceButton(Control c) {
        for (Control face : faceButtons) {
            if (face == c) return true;
        }
        return false;
    }

    private static RectF inflated(Control c, float scale) {
        final RectF r = new RectF(c.bounds);
        final float dx = r.width() * (scale - 1) / 2, dy = r.height() * (scale - 1) / 2;
        r.inset(-dx, -dy);
        return r;
    }

    /** The finger is up: what it held lets go (the game's touch ends there). */
    private void release(int id, float px, float py) {
        final Finger f = fingers.get(id);
        if (f == null) return;
        if (f.toGame) toGame(f.device, id, SDL_TOUCH_UP, px, py, 0);
        fingers.remove(id);
    }

    /** Every finger lets go: the controls and the game's touches. */
    private void releaseAll() {
        for (int i = fingers.size() - 1; i >= 0; i--) {
            final Finger f = fingers.valueAt(i);
            release(fingers.keyAt(i), f.x, f.y);
        }
        if (active()) send();
    }

    /** The fingers on controls let go (the control device changed); the game keeps its touches. */
    private void releaseControls() {
        for (int i = fingers.size() - 1; i >= 0; i--) {
            if (!fingers.valueAt(i).toGame) fingers.removeAt(i);
        }
        if (active()) send();
    }

    // --- the game's touches --------------------------------------------------------------------------

    private boolean onGame(float px, float py) {
        return game != null && game.getWidth() > 1 && game.getHeight() > 1
                && px >= game.getLeft() && px < game.getRight() && py >= game.getTop() && py < game.getBottom();
    }

    /** A finger on no control, to the game as the surface would have sent it (SDLSurface.onTouch). */
    private void toGame(int device, int id, int action, float px, float py, float pressure) {
        if (game == null || game.getWidth() <= 1 || game.getHeight() <= 1) return;
        final float nx = clamp01((px - game.getLeft()) / (game.getWidth() - 1));
        final float ny = clamp01((py - game.getTop()) / (game.getHeight() - 1));
        try {
            SDLActivity.onNativeTouch(device, id, action, nx, ny, Math.min(pressure, 1f));
        } catch (UnsatisfiedLinkError e) {
            Log.w(TAG, "touch controls: no SDL to pass a touch to", e);
        }
    }

    private static float clamp01(float v) {
        return Math.max(0f, Math.min(1f, v));
    }

    // --- the pad -----------------------------------------------------------------------------------

    /** The controls' state to the runtime, when it changed. */
    private void send() {
        int buttons = 0, sx = 0, sy = 0, cx = 0, cy = 0;
        for (int i = 0; i < fingers.size(); i++) {
            final Finger f = fingers.valueAt(i);
            final Control c = f.control;
            if (c == null) continue;
            switch (c.kind) {
                case BUTTON:
                    buttons |= c.bit;
                    break;
                case DPAD:
                    buttons |= dpadBits(f.x - c.bounds.centerX(), f.y - c.bounds.centerY(), c.bounds.width() * 0.12f);
                    break;
                case STICK: {
                    final int[] v = stickValue(f.x - c.bounds.centerX(), f.y - c.bounds.centerY(), stickRadius, 0.12f);
                    sx = v[0];
                    sy = v[1];
                    break;
                }
                case CSTICK: {
                    // The C stick reaches the edge of its gate halfway out from its center (it is flicked, not held).
                    final int[] v = stickValue(f.x - c.bounds.centerX(), f.y - c.bounds.centerY(),
                            c.bounds.width() * 0.25f, 0.4f);
                    cx = v[0];
                    cy = v[1];
                    break;
                }
                default:
                    break;
            }
        }
        if (buttons == lastButtons && sx == lastSx && sy == lastSy && cx == lastCx && cy == lastCy) return;
        lastButtons = buttons;
        lastSx = sx;
        lastSy = sy;
        lastCx = cx;
        lastCy = cy;
        try {
            nativeSetPad(buttons, sx, sy, cx, cy, (buttons & PAD_TRIGGER_L) != 0 ? 255 : 0,
                    (buttons & PAD_TRIGGER_R) != 0 ? 255 : 0);
        } catch (UnsatisfiedLinkError e) {
            Log.w(TAG, "touch controls: the game's library has no touch pad", e);
        }
    }

    /** A drag (screen pixels, y down) to a GameCube stick: up and right positive, inside a round gate. */
    private static int[] stickValue(float dx, float dy, float reach, float deadZone) {
        float vx = dx / reach, vy = -dy / reach;
        final float length = (float) Math.hypot(vx, vy);
        if (length < deadZone) return new int[] {0, 0};
        if (length > 1) {
            vx /= length;
            vy /= length;
        }
        return new int[] {Math.round(vx * STICK_MAX), Math.round(vy * STICK_MAX)};
    }

    /** Eight ways: a direction counts once the touch is that far from the center on its axis. */
    private static int dpadBits(float dx, float dy, float deadZone) {
        int bits = 0;
        final float ax = Math.abs(dx), ay = Math.abs(dy);
        // A diagonal only when the two are near each other (within about 22.5 degrees of it).
        final boolean both = Math.min(ax, ay) > Math.max(ax, ay) * 0.41f;
        if (ax > deadZone && (both || ax >= ay)) bits |= dx > 0 ? PAD_BUTTON_RIGHT : PAD_BUTTON_LEFT;
        if (ay > deadZone && (both || ay > ax)) bits |= dy > 0 ? PAD_BUTTON_DOWN : PAD_BUTTON_UP;
        return bits;
    }

    // --- drawing: outlines and labels; a control is filled only while it is held ------------------

    private static final int OUTLINE = 0xC8;
    private static final int HELD = 0x58;

    @Override
    protected void onDraw(Canvas canvas) {
        if (!active()) return;
        final int held = Math.max(lastButtons, 0);
        for (Control c : controls) {
            switch (c.kind) {
                case BUTTON:
                    drawButton(canvas, c, (held & c.bit) != 0);
                    break;
                case DPAD:
                    drawDpad(canvas, c, held);
                    break;
                case CSTICK:
                    drawCStick(canvas, c);
                    break;
                case STICK:
                    drawStick(canvas);
                    break;
                default:
                    break;
            }
        }
    }

    private void drawButton(Canvas canvas, Control c, boolean down) {
        stroke.setColor(withAlpha(c.color, OUTLINE));
        fill.setColor(withAlpha(c.color, HELD));
        if (c.round) {
            final float radius = c.bounds.width() / 2;
            if (down) canvas.drawCircle(c.bounds.centerX(), c.bounds.centerY(), radius, fill);
            canvas.drawCircle(c.bounds.centerX(), c.bounds.centerY(), radius, stroke);
        } else {
            final float corner = c.bounds.height() / 2;
            if (down) canvas.drawRoundRect(c.bounds, corner, corner, fill);
            canvas.drawRoundRect(c.bounds, corner, corner, stroke);
        }
        label(canvas, c.label, c.color, c.bounds.centerX(), c.bounds.centerY(), c == start ? 0.7f : 1f);
    }

    private void drawDpad(Canvas canvas, Control c, int held) {
        final float cx = c.bounds.centerX(), cy = c.bounds.centerY(), s = c.bounds.width() / 3;
        final int[][] arms = {{0, -1, PAD_BUTTON_UP}, {0, 1, PAD_BUTTON_DOWN}, {-1, 0, PAD_BUTTON_LEFT}, {1, 0, PAD_BUTTON_RIGHT}};
        fill.setColor(withAlpha(c.color, HELD));
        for (int[] arm : arms) {
            if ((held & arm[2]) == 0) continue;
            canvas.drawRect(cx + arm[0] * s - s / 2, cy + arm[1] * s - s / 2, cx + arm[0] * s + s / 2,
                    cy + arm[1] * s + s / 2, fill);
        }
        stroke.setColor(withAlpha(c.color, OUTLINE));
        canvas.drawPath(dpadOutline, stroke);
    }

    private void drawStick(Canvas canvas) {
        final float cx = stick.bounds.centerX(), cy = stick.bounds.centerY();
        float knobX = cx, knobY = cy;
        boolean held = false;
        for (int i = 0; i < fingers.size(); i++) {
            final Finger f = fingers.valueAt(i);
            if (f.control != stick) continue;
            held = true;
            final float dx = f.x - cx, dy = f.y - cy, len = (float) Math.hypot(dx, dy);
            final float k = len > stickRadius ? stickRadius / len : 1;
            knobX = cx + dx * k;
            knobY = cy + dy * k;
        }
        stroke.setColor(withAlpha(stick.color, OUTLINE));
        canvas.drawCircle(cx, cy, stickRadius, stroke);
        if (held) {
            fill.setColor(withAlpha(stick.color, HELD));
            canvas.drawCircle(knobX, knobY, stickRadius * 0.45f, fill);
        }
        canvas.drawCircle(knobX, knobY, stickRadius * 0.45f, stroke);
    }

    private void drawCStick(Canvas canvas, Control c) {
        final float cx = c.bounds.centerX(), cy = c.bounds.centerY(), radius = c.bounds.width() / 2;
        stroke.setColor(withAlpha(c.color, OUTLINE));
        canvas.drawCircle(cx, cy, radius, stroke);
        float knobX = cx, knobY = cy;
        final boolean deflected = lastCx != 0 || lastCy != 0;
        if (deflected) {
            knobX = cx + lastCx / (float) STICK_MAX * radius * 0.6f;
            knobY = cy - lastCy / (float) STICK_MAX * radius * 0.6f;
            fill.setColor(withAlpha(c.color, HELD));
            canvas.drawCircle(knobX, knobY, radius * 0.4f, fill);
        }
        canvas.drawCircle(knobX, knobY, radius * 0.4f, stroke);
        label(canvas, c.label, c.color, knobX, knobY, 0.8f);
    }

    private void label(Canvas canvas, String s, int color, float cx, float cy, float scale) {
        if (s.isEmpty()) return;
        final float size = text.getTextSize();
        text.setTextSize(size * scale);
        text.setColor(withAlpha(color, 0xF0));
        canvas.drawText(s, cx, cy - (text.descent() + text.ascent()) / 2, text);
        text.setTextSize(size);
    }

    private static int withAlpha(int color, int alpha) {
        return (color & 0x00FFFFFF) | (alpha << 24);
    }
}
