import 'dart:math';
import 'package:path/path.dart' as p;
import 'package:sqflite/sqflite.dart';
import '../models/registered_person.dart';

class MatchResult {
  final RegisteredPerson person;
  final double score; // Cosine similarity [0.0, 1.0]
  final double fullFaceScore;
  final double periocularScore;
  final bool isAmbiguousTwin;
  final double marginGap;

  MatchResult({
    required this.person,
    required this.score,
    required this.fullFaceScore,
    required this.periocularScore,
    required this.isAmbiguousTwin,
    required this.marginGap,
  });
}

class LocalDbService {
  static final LocalDbService _instance = LocalDbService._internal();
  factory LocalDbService() => _instance;
  LocalDbService._internal();

  Database? _db;

  Future<Database> get database async {
    if (_db != null) return _db!;
    _db = await _initDatabase();
    return _db!;
  }

  Future<Database> _initDatabase() async {
    final dbPath = await getDatabasesPath();
    final path = p.join(dbPath, 'face_recognition_vault.db');

    return await openDatabase(
      path,
      version: 1,
      onCreate: (db, version) async {
        await db.execute('''
          CREATE TABLE persons (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            full_face_vector TEXT NOT NULL,
            periocular_vector TEXT NOT NULL,
            registered_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL,
            is_synced INTEGER NOT NULL DEFAULT 0
          )
        ''');
        await db.execute('CREATE INDEX idx_persons_updated ON persons(updated_at)');
      },
    );
  }

  Future<void> insertPerson(RegisteredPerson person) async {
    final db = await database;
    await db.insert(
      'persons',
      person.toMap(),
      conflictAlgorithm: ConflictAlgorithm.replace,
    );
  }

  Future<List<RegisteredPerson>> getAllPersons() async {
    final db = await database;
    final List<Map<String, dynamic>> maps = await db.query('persons');
    return maps.map((m) => RegisteredPerson.fromMap(m)).toList();
  }

  Future<int> getPersonCount() async {
    final db = await database;
    final res = await db.rawQuery('SELECT COUNT(*) as cnt FROM persons');
    return Sqflite.firstIntValue(res) ?? 0;
  }

  Future<void> deletePerson(String id) async {
    final db = await database;
    await db.delete('persons', where: 'id = ?', whereArgs: [id]);
  }

  /// Cosine similarity between two L2-normalized vectors.
  /// When vectors are normalized to unit length, cosine similarity = dot product.
  double cosineSimilarity(List<double> v1, List<double> v2) {
    if (v1.isEmpty || v2.isEmpty || v1.length != v2.length) return 0.0;
    double dot = 0.0;
    double mag1 = 0.0;
    double mag2 = 0.0;
    for (int i = 0; i < v1.length; i++) {
      dot += v1[i] * v2[i];
      mag1 += v1[i] * v1[i];
      mag2 += v2[i] * v2[i];
    }
    if (mag1 == 0 || mag2 == 0) return 0.0;
    return dot / (sqrt(mag1) * sqrt(mag2));
  }

  /// Finds the best matching person using dual-vector fusion + twin margin check.
  /// Weighted score: 65% full-face + 35% periocular.
  /// If top 2 scores are both > 0.62 and separation is < 0.07, marks as ambiguous twin.
  MatchResult? findBestMatch({
    required List<double> queryFullFace,
    required List<double> queryPeriocular,
    required List<RegisteredPerson> cachedGallery,
    double threshold = 0.60,
    double twinThreshold = 0.62,
    double minMargin = 0.07,
  }) {
    if (cachedGallery.isEmpty) return null;

    final scored = <Map<String, dynamic>>[];

    for (final person in cachedGallery) {
      final ffSim = cosineSimilarity(queryFullFace, person.fullFaceEmbedding);
      final periSim = (queryPeriocular.isNotEmpty && person.periocularEmbedding.isNotEmpty)
          ? cosineSimilarity(queryPeriocular, person.periocularEmbedding)
          : ffSim;

      // Fusion: full-face dominates, periocular rescues occlusions/masks/beards
      final combinedScore = (ffSim * 0.65) + (periSim * 0.35);

      scored.add({
        'person': person,
        'combined': combinedScore,
        'fullFace': ffSim,
        'periocular': periSim,
      });
    }

    // Sort descending by combined score
    scored.sort((a, b) => (b['combined'] as double).compareTo(a['combined'] as double));

    final top = scored.first;
    final topScore = top['combined'] as double;

    if (topScore < threshold) return null;

    bool isAmbiguous = false;
    double margin = 1.0;

    if (scored.length > 1) {
      final runnerUpScore = scored[1]['combined'] as double;
      margin = topScore - runnerUpScore;
      if (topScore >= twinThreshold && runnerUpScore >= twinThreshold && margin < minMargin) {
        isAmbiguous = true;
      }
    }

    return MatchResult(
      person: top['person'] as RegisteredPerson,
      score: topScore,
      fullFaceScore: top['fullFace'] as double,
      periocularScore: top['periocular'] as double,
      isAmbiguousTwin: isAmbiguous,
      marginGap: margin,
    );
  }
}
