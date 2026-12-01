import 'package:flutter_test/flutter_test.dart';
import 'package:my_app/main.dart';

void main() {
  testWidgets('App smoke test', (WidgetTester tester) async {
    await tester.pumpWidget(const FaceRecognitionApp());
    expect(find.text('Concert Face Pass'), findsOneWidget);
  });
}
