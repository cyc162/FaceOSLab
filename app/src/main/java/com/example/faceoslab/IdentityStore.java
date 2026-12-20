package com.example.faceoslab;

import android.content.Context;
import android.content.SharedPreferences;
import android.util.Base64;

import org.json.JSONArray;
import org.json.JSONObject;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Consent-based local identity templates. Embeddings, profile fields and the
 * small face thumbnail are stored together in one AES-GCM encrypted payload.
 * No original camera frame is retained.
 */
public final class IdentityStore {
    public static final float MATCH_THRESHOLD = 0.55f;
    private static final String KEY = "encrypted_mbf_v1";
    private final SharedPreferences prefs;
    private final TemplateVault vault = new TemplateVault();

    public IdentityStore(Context context) {
        prefs = context.getSharedPreferences("face_templates", Context.MODE_PRIVATE);
    }

    private JSONArray read() throws Exception {
        String encrypted = prefs.getString(KEY, null);
        return encrypted == null ? new JSONArray()
                : new JSONArray(new String(vault.decrypt(encrypted), StandardCharsets.UTF_8));
    }

    private void write(JSONArray entries) throws Exception {
        if (!prefs.edit().putString(KEY,
                vault.encrypt(entries.toString().getBytes(StandardCharsets.UTF_8))).commit()) {
            throw new IllegalStateException("模板写入失败");
        }
    }

    private static float[] vector(JSONObject item) throws Exception {
        JSONArray a = item.getJSONArray("embedding");
        if (a.length() != 512) throw new IllegalStateException("模板维度异常");
        float[] v = new float[512];
        for (int i = 0; i < v.length; i++) {
            v[i] = (float) a.getDouble(i);
            if (!Float.isFinite(v[i])) throw new IllegalStateException("模板数值异常");
        }
        return v;
    }

    public synchronized List<String> names() throws Exception {
        List<String> names = new ArrayList<>();
        for (Record record : records()) names.add(record.name);
        return names;
    }

    /**
     * Returns one display record per identity. The newest template supplies the
     * editable profile, while the newest non-empty thumbnail is retained. This
     * prevents an older template without a portrait from hiding a valid portrait.
     */
    public synchronized List<Record> records() throws Exception {
        JSONArray a = read();
        Map<String, JSONObject> latestByName = new LinkedHashMap<>();
        Map<String, String> portraitByName = new LinkedHashMap<>();
        for (int i = 0; i < a.length(); i++) {
            JSONObject item = a.getJSONObject(i);
            String name = item.optString("name", "");
            if (name.isEmpty()) continue;
            JSONObject previous = latestByName.get(name);
            if (previous == null || item.optLong("created", 0L) >= previous.optLong("created", 0L)) {
                latestByName.put(name, item);
            }
            String portrait = item.optString("thumbnail", "");
            if (!portrait.isEmpty()) portraitByName.put(name, portrait);
        }

        List<Record> result = new ArrayList<>();
        for (Map.Entry<String, JSONObject> entry : latestByName.entrySet()) {
            JSONObject item = entry.getValue();
            String name = entry.getKey();
            String portrait = item.optString("thumbnail", "");
            if (portrait.isEmpty()) portrait = portraitByName.getOrDefault(name, "");
            result.add(new Record(
                    name,
                    item.optString("studentId", ""),
                    item.optString("department", ""),
                    item.optString("note", ""),
                    portrait,
                    item.optLong("created", 0L)
            ));
        }
        Collections.sort(result, (left, right) -> Long.compare(right.createdAt, left.createdAt));
        return result;
    }

    public synchronized Match match(float[] embedding) throws Exception {
        return match(read(), embedding);
    }

    private Match match(JSONArray a, float[] embedding) throws Exception {
        String best = null;
        float score = -1f;
        for (int i = 0; i < a.length(); i++) {
            JSONObject item = a.getJSONObject(i);
            float s = W600kMbfEmbedder.cosineSimilarity(embedding, vector(item));
            if (s > score) {
                score = s;
                best = item.getString("name");
            }
        }
        return new Match(score >= MATCH_THRESHOLD ? best : null, score, a.length());
    }

    /** Backward-compatible overload for callers that do not provide profile data. */
    public synchronized void register(String name, float[] embedding) throws Exception {
        register(name, embedding, "", "", "", null);
    }

    public synchronized void register(String name, float[] embedding,
                                      String studentId, String department, String note,
                                      byte[] thumbnailJpeg) throws Exception {
        name = clean(name, 40, "姓名");
        studentId = cleanOptional(studentId, 32);
        department = cleanOptional(department, 60);
        note = cleanOptional(note, 120);
        if (embedding == null || embedding.length != 512) {
            throw new IllegalArgumentException("无有效特征");
        }
        if (thumbnailJpeg != null && thumbnailJpeg.length > 48 * 1024) {
            throw new IllegalArgumentException("头像缩略图过大，请重新采集");
        }

        JSONArray a = read();
        Match best = match(a, embedding);
        int same = 0;
        for (int i = 0; i < a.length(); i++) {
            if (name.equals(a.getJSONObject(i).getString("name"))) same++;
        }
        if (best.name != null && !best.name.equals(name)) {
            throw new IllegalArgumentException("与现有模板相似，拒绝重复注册；请检查身份");
        }
        if (same > 0 && !name.equals(best.name)) {
            throw new IllegalArgumentException("同名模板与当前人脸未匹配，请核对姓名");
        }
        if (same >= 3) throw new IllegalArgumentException("该姓名已有 3 个模板，可先删除再注册");
        if (a.length() >= 60) throw new IllegalArgumentException("教学版最多保存 60 个模板");

        JSONArray v = new JSONArray();
        for (float f : embedding) {
            if (!Float.isFinite(f)) throw new IllegalArgumentException("特征无效");
            v.put((double) f);
        }

        JSONObject item = new JSONObject();
        item.put("name", name);
        item.put("studentId", studentId);
        item.put("department", department);
        item.put("note", note);
        item.put("thumbnail", thumbnailJpeg == null ? ""
                : Base64.encodeToString(thumbnailJpeg, Base64.NO_WRAP));
        item.put("embedding", v);
        item.put("created", System.currentTimeMillis());
        a.put(item);
        write(a);
    }

    private static String clean(String value, int max, String label) {
        String result = value == null ? "" : value.trim();
        if (result.isEmpty()) throw new IllegalArgumentException(label + "不能为空");
        if (result.length() > max) throw new IllegalArgumentException(label + "不能超过 " + max + " 个字符");
        return result;
    }

    private static String cleanOptional(String value, int max) {
        String result = value == null ? "" : value.trim();
        if (result.length() > max) result = result.substring(0, max);
        return result;
    }

    /**
     * Updates the editable profile for every template belonging to one identity.
     * Embedding vectors, portraits and registration timestamps are deliberately
     * left untouched. Renaming to an existing identity is rejected to avoid
     * merging two people's face templates accidentally.
     */
    public synchronized void updateProfile(String oldName, String newName,
                                            String studentId, String department,
                                            String note) throws Exception {
        oldName = clean(oldName, 40, "原姓名");
        newName = clean(newName, 40, "姓名");
        studentId = cleanOptional(studentId, 32);
        department = cleanOptional(department, 60);
        note = cleanOptional(note, 120);

        JSONArray a = read();
        boolean foundOld = false;
        if (!oldName.equals(newName)) {
            for (int i = 0; i < a.length(); i++) {
                JSONObject item = a.getJSONObject(i);
                if (newName.equals(item.optString("name", ""))) {
                    throw new IllegalArgumentException("该姓名已存在，请使用其他姓名");
                }
            }
        }
        for (int i = 0; i < a.length(); i++) {
            JSONObject item = a.getJSONObject(i);
            if (oldName.equals(item.optString("name", ""))) {
                item.put("name", newName);
                item.put("studentId", studentId);
                item.put("department", department);
                item.put("note", note);
                item.put("profileUpdated", System.currentTimeMillis());
                foundOld = true;
            }
        }
        if (!foundOld) throw new IllegalArgumentException("身份档案不存在，可能已被删除");
        write(a);
    }

    /** Updates only the portrait for all templates of an identity. */
    public synchronized void updateThumbnail(String name, byte[] thumbnailJpeg) throws Exception {
        name = clean(name, 40, "姓名");
        if (thumbnailJpeg == null || thumbnailJpeg.length == 0) {
            throw new IllegalArgumentException("头像图片为空，请重新采集");
        }
        if (thumbnailJpeg.length > 48 * 1024) {
            throw new IllegalArgumentException("头像缩略图过大，请重新采集");
        }
        String encoded = Base64.encodeToString(thumbnailJpeg, Base64.NO_WRAP);
        JSONArray a = read();
        boolean found = false;
        for (int i = 0; i < a.length(); i++) {
            JSONObject item = a.getJSONObject(i);
            if (name.equals(item.optString("name", ""))) {
                item.put("thumbnail", encoded);
                item.put("thumbnailUpdated", System.currentTimeMillis());
                found = true;
            }
        }
        if (!found) throw new IllegalArgumentException("身份档案不存在，可能已被删除");
        write(a);
    }

    public synchronized void delete(String name) throws Exception {
        JSONArray a = read(), out = new JSONArray();
        for (int i = 0; i < a.length(); i++) {
            JSONObject item = a.getJSONObject(i);
            if (!name.equals(item.getString("name"))) out.put(item);
        }
        write(out);
    }

    public synchronized void clear() throws Exception {
        if (!prefs.edit().remove(KEY).commit()) throw new IllegalStateException("清空失败");
    }

    public static final class Record {
        public final String name;
        public final String studentId;
        public final String department;
        public final String note;
        /** Base64 JPEG thumbnail; the enclosing JSON is AES-GCM encrypted. */
        public final String thumbnailBase64;
        public final long createdAt;

        Record(String name, String studentId, String department, String note,
               String thumbnailBase64, long createdAt) {
            this.name = name;
            this.studentId = studentId;
            this.department = department;
            this.note = note;
            this.thumbnailBase64 = thumbnailBase64;
            this.createdAt = createdAt;
        }
    }

    public static final class Match {
        public final String name;
        public final float score;
        public final int count;

        Match(String name, float score, int count) {
            this.name = name;
            this.score = score;
            this.count = count;
        }
    }
}
