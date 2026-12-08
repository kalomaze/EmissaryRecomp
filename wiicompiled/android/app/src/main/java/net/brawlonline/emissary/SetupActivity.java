package net.brawlonline.emissary;

import android.app.Activity;
import android.app.AlertDialog;
import android.database.Cursor;
import android.provider.DocumentsContract;
import android.text.InputType;
import android.widget.EditText;
import android.widget.Switch;
import android.content.Intent;
import android.graphics.Color;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.ParcelFileDescriptor;
import android.view.Gravity;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.channels.FileChannel;

/**
 * The launcher screen: imports what the game needs from files on the device, through Android's document picker
 * (no adb, no root), then starts {@link GameActivity}.
 *
 * <ul>
 * <li>The Brawl disc: an .iso, .ciso or .wbfs of Super Smash Bros. Brawl (USA), extracted into
 * Android/data/net.brawlonline.emissary/files/game (sys/, files/).</li>
 * <li>Optionally a Project+ SD card image (Dolphin's sd.raw, as Brawl Online keeps it): copied to files/sd.raw,
 * and its Project+/RSBE01.GCT and GC.TXT to files/Codes, where the runtime looks for an sd.raw's codes.</li>
 * <li>Brawl Online (online play, {@link Online}): the online card and the netplay save template, downloaded from
 * Project+'s release with Brawl Online's plugin put on the card ({@link ProjectPlusDownload}), or imported (the PC
 * launcher's pponline-sd/sd.raw and netplay/User/NetplaySave folder); and the account, signed in here.</li>
 * </ul>
 * With a disc already imported the game starts straight away; the "Emissary setup" launcher icon (or the
 * extra "setup") shows this screen again.
 */
public final class SetupActivity extends Activity {
    private static final int PICK_DISC = 1, PICK_SD = 2, PICK_NETPLAY_SAVE = 3;

    private final Handler main = new Handler(Looper.getMainLooper());
    private TextView status;
    private ProgressBar progress;
    private Button discButton, sdButton, downloadButton, playButton, vanillaButton, saveButton, signInButton;
    private Switch onlineSwitch;
    private volatile boolean busy;
    private final java.util.concurrent.atomic.AtomicBoolean cancelDownload = new java.util.concurrent.atomic.AtomicBoolean();

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        final boolean asked = getIntent().getBooleanExtra("setup", false) || (getIntent().getComponent() != null
                && getIntent().getComponent().getClassName().endsWith(".Setup"));
        if (hasDisc() && !asked && savedInstanceState == null) {
            play();
            return;
        }
        buildUi();
        refresh();
    }

    private File gameDir() { return GameActivity.gameDir(this); }

    private File dataDir() { return GameActivity.dataDir(this); }

    private boolean hasDisc() { return new File(gameDir(), "sys/main.dol").isFile(); }

    private boolean hasSd() { return new File(dataDir(), "sd.raw").isFile(); }

    private void buildUi() {
        final int pad = dp(20);
        final LinearLayout column = new LinearLayout(this);
        column.setOrientation(LinearLayout.VERTICAL);
        column.setPadding(pad, pad, pad, pad);
        column.setGravity(Gravity.CENTER_HORIZONTAL);

        final TextView title = new TextView(this);
        title.setText("Emissary");
        title.setTextSize(28);
        title.setTextColor(Color.WHITE);
        column.addView(title);

        status = new TextView(this);
        status.setTextSize(15);
        status.setTextColor(0xFFDDDDDD);
        status.setPadding(0, dp(12), 0, dp(12));
        column.addView(status);

        progress = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        progress.setMax(1000);
        progress.setVisibility(ProgressBar.GONE);
        column.addView(progress, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(24)));

        discButton = button(column, "Import Brawl disc (.iso / .ciso / .wbfs)", v -> pick(PICK_DISC));
        downloadButton = button(column, "Download Project+ with Brawl Online (" + (ProjectPlusDownload.DOWNLOAD_BYTES >> 20)
                + " MB; needs " + (ProjectPlusDownload.CARD_BYTES >> 20) + " MB free)", v -> downloadCard());
        sdButton = button(column, "Import Project+ SD card (sd.raw; Brawl Online's pponline-sd/sd.raw for online)", v -> pick(PICK_SD));
        vanillaButton = button(column, "Remove SD card (play vanilla Brawl)", v -> removeSd());

        final TextView online = new TextView(this);
        online.setText("Brawl Online");
        online.setTextSize(20);
        online.setTextColor(Color.WHITE);
        online.setPadding(0, dp(20), 0, 0);
        column.addView(online);
        onlineSwitch = new Switch(this);
        onlineSwitch.setText("Play online (Brawl Online's menus, matchmaking and rooms)");
        onlineSwitch.setTextColor(0xFFDDDDDD);
        onlineSwitch.setChecked(Online.enabled(this));
        onlineSwitch.setOnCheckedChangeListener((v, on) -> {
            Online.setEnabled(this, on);
            refresh();
        });
        column.addView(onlineSwitch);
        signInButton = button(column, "Sign in", v -> {
            if (Online.signedIn(this)) {
                Online.signOut(this);
                refresh();
            } else {
                signIn();
            }
        });
        saveButton = button(column, "Import netplay save (the launcher's NetplaySave folder)", v -> pick(PICK_NETPLAY_SAVE));
        playButton = button(column, LauncherActivity.hasLauncher(this) ? "Done" : "Play", v -> play());

        final ScrollView scroll = new ScrollView(this);
        scroll.setBackgroundColor(0xFF15171C);
        scroll.addView(column);
        setContentView(scroll);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }

    private Button button(LinearLayout parent, String text, android.view.View.OnClickListener click) {
        final Button b = new Button(this);
        b.setText(text);
        b.setAllCaps(false);
        b.setOnClickListener(click);
        final LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.topMargin = dp(8);
        parent.addView(b, lp);
        return b;
    }

    private int dp(int v) { return Math.round(v * getResources().getDisplayMetrics().density); }

    private void refresh() {
        final StringBuilder s = new StringBuilder();
        s.append(hasDisc() ? "Brawl disc: imported." : "Brawl disc: not imported yet. Choose your Super Smash Bros. Brawl (USA) disc image.");
        s.append('\n');
        s.append(hasSd() ? "SD card: " + (Online.hasOnlineCard(this) ? "Brawl Online's (Project+ with the online plugin)."
                         : new File(dataDir(), "Codes/RSBE01.gct").isFile() ? "Project+ (codes found)." : "imported, no Project+ codes on it.")
                         : "SD card: none (vanilla Brawl).");
        final String[] account = Online.account(this);
        s.append("\n\nBrawl Online: ");
        if (!Online.enabled(this)) s.append("off (offline play).");
        else if (Online.active(this)) s.append("ready.");
        else s.append("needs ").append(Online.missing(this)).append(" (plays offline until then).");
        s.append("\nAccount: ").append(account == null ? "not signed in." : account[0] + " (" + account[1] + ")");
        s.append("\nOnline card: ").append(Online.hasOnlineCard(this) ? "yes" : hasSd() ? "no (this card has no Brawl Online plugin)" : "no");
        s.append(", netplay save: ").append(Online.hasNetplaySave(this) ? "yes" : "no").append('.');
        status.setText(s);
        signInButton.setText(account == null ? "Sign in" : "Sign out (" + account[1] + ")");
        signInButton.setEnabled(!busy);
        saveButton.setEnabled(!busy);
        discButton.setEnabled(!busy);
        sdButton.setEnabled(!busy);
        downloadButton.setVisibility(ProjectPlusDownload.available(this) ? android.view.View.VISIBLE : android.view.View.GONE);
        downloadButton.setEnabled(!busy || downloading);
        downloadButton.setText(downloading ? "Cancel the download"
                : (Online.hasOnlineCard(this) ? "Download Project+ with Brawl Online again (" : "Download Project+ with Brawl Online (")
                        + (ProjectPlusDownload.DOWNLOAD_BYTES >> 20) + " MB; needs " + (ProjectPlusDownload.CARD_BYTES >> 20) + " MB free)");
        vanillaButton.setEnabled(!busy && hasSd());
        playButton.setEnabled(!busy && hasDisc());
    }

    private void pick(int request) {
        if (request == PICK_NETPLAY_SAVE) {
            startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE), request);
            return;
        }
        final Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("*/*");
        startActivityForResult(intent, request);
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (result != RESULT_OK || data == null || data.getData() == null) return;
        final Uri uri = data.getData();
        busy = true;
        refresh();
        progress.setVisibility(ProgressBar.VISIBLE);
        progress.setProgress(0);
        new Thread(() -> {
            String message;
            try {
                message = request == PICK_DISC ? importDisc(uri)
                        : request == PICK_SD ? importSd(uri) : importNetplaySave(uri);
            } catch (Exception e) {
                message = "Import failed: " + e.getMessage();
            }
            final String done = message;
            main.post(() -> {
                busy = false;
                progress.setVisibility(ProgressBar.GONE);
                refresh();
                status.append("\n\n" + done);
            });
        }, "import").start();
    }

    private void show(String text, long done, long total) {
        main.post(() -> {
            status.setText(text);
            if (total > 0) progress.setProgress((int) (1000L * done / total));
        });
    }

    private String importDisc(Uri uri) throws IOException {
        final File target = gameDir();
        final File partial = new File(dataDir(), "game.partial");
        deleteRecursively(partial);
        try (ParcelFileDescriptor fd = getContentResolver().openFileDescriptor(uri, "r")) {
            if (fd == null) throw new IOException("cannot open the file");
            try (FileInputStream in = new FileInputStream(fd.getFileDescriptor());
                 FileChannel channel = in.getChannel();
                 WiiDisc disc = new WiiDisc(channel)) {
                final String problem = disc.problem();
                if (!problem.isEmpty()) throw new IOException(problem);
                disc.extract(partial, (done, total, path) ->
                        show("Extracting " + disc.title + " (revision " + disc.revision + ")\n" + done + " / " + total + "  " + path, done, total));
            }
        }
        deleteRecursively(target);
        if (!partial.renameTo(target)) throw new IOException("cannot move the extracted disc into place");
        return "Disc imported.";
    }

    private String importSd(Uri uri) throws IOException {
        final File partial = new File(dataDir(), "sd.raw.partial");
        try (InputStream in = getContentResolver().openInputStream(uri); OutputStream out = new FileOutputStream(partial)) {
            if (in == null) throw new IOException("cannot open the file");
            long size = -1;
            try (ParcelFileDescriptor fd = getContentResolver().openFileDescriptor(uri, "r")) {
                if (fd != null) size = fd.getStatSize();
            } catch (IOException ignored) {
            }
            final byte[] buffer = new byte[1 << 20];
            long copied = 0;
            int n;
            while ((n = in.read(buffer)) > 0) {
                out.write(buffer, 0, n);
                copied += n;
                if (size > 0 && (copied & ((16 << 20) - 1)) < n) {
                    show("Copying SD card: " + (copied >> 20) + " / " + (size >> 20) + " MB", (int) (copied >> 20), (int) (size >> 20));
                }
            }
        }
        return adoptCard(partial);
    }

    /** A card copied or made at partial becomes files/sd.raw, with its codes in files/Codes. */
    private String adoptCard(File partial) throws IOException {
        final File image = new File(dataDir(), "sd.raw");
        final byte[] codes, gcTxt;
        try (Fat32Image card = new Fat32Image(partial)) {
            codes = card.readFile("/Project+/RSBE01.GCT");
            gcTxt = card.readFile("/Project+/GC.TXT");
        } catch (IOException e) {
            //noinspection ResultOfMethodCallIgnored
            partial.delete();
            throw e;
        }
        //noinspection ResultOfMethodCallIgnored
        image.delete();
        if (!partial.renameTo(image)) throw new IOException("cannot move the SD card into place");
        final File codesDir = new File(dataDir(), "Codes");
        deleteRecursively(codesDir);
        final boolean online = Online.checkCard(this);
        if (codes == null) return "SD card imported. It has no Project+/RSBE01.GCT, so no codes are installed.";
        //noinspection ResultOfMethodCallIgnored
        codesDir.mkdirs();
        write(new File(codesDir, "RSBE01.gct"), codes);
        if (gcTxt != null) write(new File(codesDir, "gc.txt"), gcTxt);
        return online ? "Brawl Online's SD card imported (Project+ with the online plugin)."
                      : "SD card imported with Project+'s codes. It has no Brawl Online plugin, so it plays offline only.";
    }

    private volatile boolean downloading;

    /** Project+'s card and save template from P+'s release, with Brawl Online's plugin on the card (ProjectPlusDownload). */
    private void downloadCard() {
        if (downloading) {
            cancelDownload.set(true);
            return;
        }
        cancelDownload.set(false);
        downloading = true;
        busy = true;
        refresh();
        progress.setVisibility(ProgressBar.VISIBLE);
        progress.setProgress(0);
        new Thread(() -> {
            String message;
            try {
                final File partial = ProjectPlusDownload.run(this, (text, done, total) -> show(text, done, total), cancelDownload);
                message = adoptCard(partial);
            } catch (Exception e) {
                message = cancelDownload.get() ? "Download cancelled." : "Download failed: " + e.getMessage();
                //noinspection ResultOfMethodCallIgnored
                new File(dataDir(), "sd.raw.partial").delete();
            }
            final String done = message;
            main.post(() -> {
                downloading = false;
                busy = false;
                progress.setVisibility(ProgressBar.GONE);
                refresh();
                status.append("\n\n" + done);
            });
        }, "pplus-download").start();
    }

    private void removeSd() {
        //noinspection ResultOfMethodCallIgnored
        new File(dataDir(), "sd.raw").delete();
        //noinspection ResultOfMethodCallIgnored
        Online.onlineCardMarker(this).delete();
        deleteRecursively(new File(dataDir(), "Codes"));
        refresh();
    }

    /** The account, as the launcher signs in (Online.signIn): email and password, user.json written. */
    private void signIn() {
        final LinearLayout form = new LinearLayout(this);
        form.setOrientation(LinearLayout.VERTICAL);
        form.setPadding(dp(20), dp(8), dp(20), 0);
        final EditText email = new EditText(this);
        email.setHint("Email");
        email.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS);
        form.addView(email);
        final EditText password = new EditText(this);
        password.setHint("Password");
        password.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD);
        form.addView(password);
        new AlertDialog.Builder(this)
                .setTitle("Sign in to Brawl Online")
                .setView(form)
                .setNegativeButton("Cancel", null)
                .setPositiveButton("Sign in", (d, w) -> {
                    final String e = email.getText().toString().trim(), p = password.getText().toString();
                    busy = true;
                    refresh();
                    new Thread(() -> {
                        String message;
                        try {
                            message = "Signed in as " + Online.signIn(this, e, p) + ".";
                        } catch (IOException ex) {
                            message = "Sign-in failed: " + ex.getMessage();
                        }
                        final String done = message;
                        main.post(() -> {
                            busy = false;
                            refresh();
                            status.append("\n\n" + done);
                        });
                    }, "sign-in").start();
                })
                .show();
    }

    /**
     * The netplay save template from a folder the player picked: NetplaySave itself (holding title/...) or the
     * folder that holds it (the launcher's netplay/User).
     */
    private String importNetplaySave(Uri tree) throws IOException {
        String root = DocumentsContract.getTreeDocumentId(tree);
        final String nested = childId(tree, root, "NetplaySave");
        if (childId(tree, root, "title") == null && nested != null) root = nested;
        if (childId(tree, root, "title") == null) {
            throw new IOException("that folder is not NetplaySave (it has no title folder)");
        }
        final File target = Online.netplaySave(this);
        final File partial = new File(dataDir(), "NetplaySave.partial");
        deleteRecursively(partial);
        copyDocuments(tree, root, partial, new int[] {0});
        deleteRecursively(target);
        if (!partial.renameTo(target)) throw new IOException("cannot move the netplay save into place");
        if (!Online.hasNetplaySave(this)) throw new IOException("the folder has no Brawl save (title/00010000/52534245)");
        return "Netplay save imported.";
    }

    private String childId(Uri tree, String parent, String name) {
        final Uri children = DocumentsContract.buildChildDocumentsUriUsingTree(tree, parent);
        try (Cursor c = getContentResolver().query(children, new String[] {DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                DocumentsContract.Document.COLUMN_DISPLAY_NAME}, null, null, null)) {
            while (c != null && c.moveToNext()) {
                if (name.equalsIgnoreCase(c.getString(1))) return c.getString(0);
            }
        }
        return null;
    }

    private void copyDocuments(Uri tree, String id, File target, int[] count) throws IOException {
        if (!target.mkdirs() && !target.isDirectory()) throw new IOException("cannot create " + target);
        final Uri children = DocumentsContract.buildChildDocumentsUriUsingTree(tree, id);
        try (Cursor c = getContentResolver().query(children, new String[] {DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                DocumentsContract.Document.COLUMN_DISPLAY_NAME, DocumentsContract.Document.COLUMN_MIME_TYPE}, null, null, null)) {
            while (c != null && c.moveToNext()) {
                final String child = c.getString(0), name = c.getString(1);
                if (name.contains("/") || name.equals("..") || name.equals(".")) continue;
                final File out = new File(target, name);
                if (DocumentsContract.Document.MIME_TYPE_DIR.equals(c.getString(2))) {
                    copyDocuments(tree, child, out, count);
                    continue;
                }
                try (InputStream in = getContentResolver().openInputStream(DocumentsContract.buildDocumentUriUsingTree(tree, child));
                     OutputStream o = new FileOutputStream(out)) {
                    if (in == null) throw new IOException("cannot open " + name);
                    final byte[] buffer = new byte[1 << 16];
                    int n;
                    while ((n = in.read(buffer)) > 0) o.write(buffer, 0, n);
                }
                show("Copying the netplay save: " + (++count[0]) + " files", 0, 0);
            }
        }
    }

    private void play() {
        // With Brawl Online's launcher in the app, it is the start (Play is there); without, the game.
        if (hasDisc() && LauncherActivity.hasLauncher(this)) {
            startActivity(new Intent(this, LauncherActivity.class).addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP));
        } else {
            startActivity(new Intent(this, GameActivity.class));
        }
        finish();
    }

    private static void write(File file, byte[] bytes) throws IOException {
        try (OutputStream out = new FileOutputStream(file)) {
            out.write(bytes);
        }
    }

    private static void deleteRecursively(File file) {
        final File[] children = file.listFiles();
        if (children != null) for (File child : children) deleteRecursively(child);
        //noinspection ResultOfMethodCallIgnored
        file.delete();
    }
}
