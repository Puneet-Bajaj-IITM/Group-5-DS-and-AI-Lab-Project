# Release builds shrink and rename Java classes (R8). ONNX Runtime's native
# library looks up its Java classes and methods by name through JNI, so a
# renamed class crashes the app the first time a model runs:
#   JNI DETECTED ERROR IN APPLICATION: java_class == null in call to GetMethodID
#   from ai.onnxruntime.OrtSession.run
# Keep the whole ai.onnxruntime package unchanged.
-keep class ai.onnxruntime.** { *; }
-keepclassmembers class ai.onnxruntime.** { *; }
-keepnames class ai.onnxruntime.** { *; }

# flutter_gemma pulls in MediaPipe, whose graph classes mention two proto classes that the library does not ship.
# Nothing here calls them, so R8 only needs to be told to ignore the missing classes.
-dontwarn com.google.mediapipe.proto.CalculatorProfileProto$CalculatorProfile
-dontwarn com.google.mediapipe.proto.GraphTemplateProto$CalculatorGraphTemplate
