import 'dart:convert';

/// Represents a registered person with dual facial embeddings.
/// - [fullFaceEmbedding]: 112x112 affine-aligned, hair/beard cropped face vector
/// - [periocularEmbedding]: 112x112 eye-zone crop vector (robust against haircuts, beard trims, masks)
class RegisteredPerson {
  final String id;
  final String name;
  final List<double> fullFaceEmbedding;
  final List<double> periocularEmbedding;
  final int registeredAt;
  final int updatedAt;
  final bool isSynced;

  RegisteredPerson({
    required this.id,
    required this.name,
    required this.fullFaceEmbedding,
    required this.periocularEmbedding,
    required this.registeredAt,
    required this.updatedAt,
    this.isSynced = false,
  });

  Map<String, dynamic> toMap() {
    return {
      'id': id,
      'name': name,
      'full_face_vector': jsonEncode(fullFaceEmbedding),
      'periocular_vector': jsonEncode(periocularEmbedding),
      'registered_at': registeredAt,
      'updated_at': updatedAt,
      'is_synced': isSynced ? 1 : 0,
    };
  }

  factory RegisteredPerson.fromMap(Map<String, dynamic> map) {
    List<double> parseVector(dynamic raw) {
      if (raw is String) {
        final List<dynamic> list = jsonDecode(raw);
        return list.map((e) => (e as num).toDouble()).toList();
      } else if (raw is List) {
        return raw.map((e) => (e as num).toDouble()).toList();
      }
      return [];
    }

    return RegisteredPerson(
      id: map['id'] as String,
      name: map['name'] as String,
      fullFaceEmbedding: parseVector(map['full_face_vector']),
      periocularEmbedding: parseVector(map['periocular_vector']),
      registeredAt: map['registered_at'] as int,
      updatedAt: map['updated_at'] as int,
      isSynced: (map['is_synced'] as int? ?? 0) == 1,
    );
  }
}
