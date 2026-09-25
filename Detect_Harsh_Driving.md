# Detect Harsh Driving

## You

My question is, um, you know how, like with 360, you can go ahead and detect, um, people driving, right? We more or less wanted to understand how we can detect harsh driving. We can detect harsh, like let's say, you know how, like, the kids these days, they ride illegally with, like, road bikes, like dirt bikes, or blah, blah. And they go into main roads and blah, they do really harsh stuff. Is GPS exact enough to go ahead and see if they're on the main road or the side road, detect those sort of things? Or if there's something we can do, like a readily available phone to go ahead and detect these things?

## ChatGPT

Yes — **a phone can realistically detect a lot of what you're describing**, but I would not rely on GPS alone.

### The key idea: sensor fusion

A modern phone already has most of the sensors you'd need:

- **GNSS/GPS** → where the rider is and approximate speed
- **Accelerometer** → hard acceleration/braking, impacts, bumps
- **Gyroscope** → rapid turning/leaning/rotation
- **Magnetometer** → heading assistance
- **Camera** → road/vehicle/lane/environment recognition
- **Map data** → what type of road the rider is actually on

Research has already demonstrated that smartphone accelerometer + gyroscope + GPS data can detect harsh braking, acceleration, and cornering. 

### But GPS alone isn't enough for "main road vs side road"

A normal smartphone's GPS is typically around **4.9 m (16 ft) accuracy under open sky**, and it can get substantially worse around buildings, trees, bridges, etc. 

So imagine:

```text
        MAIN ROAD
=============================
       |     |
       |     |  SIDE ROAD
       |  📱 |
       |     |
```

If the main road and side road are only ~10–20 ft apart, raw GPS could potentially put the phone on the wrong road.

However, you can use **map matching**:

```text
GPS points
    ↓
Sensor fusion
(GPS + accelerometer + gyro)
    ↓
Road network
    ↓
Map matching algorithm
    ↓
"Probably on Main St"
```

Map-matching algorithms specifically exist to take noisy smartphone GNSS trajectories and determine which road the vehicle is traveling on. 

### And you can go further

If your goal is something like **detecting unusually aggressive riding/driving**, I'd structure it as multiple independent signals:

| Signal | Phone can detect? | Example |
|---|---|---|
| Speed | ✅ | 45 mph |
| Sudden acceleration | ✅ | 0 → 35 mph rapidly |
| Hard braking | ✅ | Large negative acceleration |
| Sharp turn | ✅ | High lateral acceleration |
| Repeated aggressive maneuvers | ✅ | Multiple events |
| Road being used | ⚠️ | GPS + map matching |
| Main road vs side road | ⚠️/✅ | Better with map + sensors |
| Lane-level position | ⚠️ | GPS alone isn't reliable |
| Riding on sidewalk/shoulder | ⚠️ | GPS + map + camera is much better |
| Vehicle type | ⚠️ | Camera/ML can help |

There is actually recent research combining **GNSS + IMU + a forward-facing camera** for lane-level localization; the camera helps correct the position when GNSS isn't sufficiently precise. 

### For your particular idea

If you're thinking of building something that runs **on an ordinary phone**, I'd actually make the architecture:

```text
             PHONE
               │
       ┌───────┼────────┐
       ↓       ↓        ↓
      GPS    IMU      Camera
       │    accel +      │
       │     gyro        │
       └───────┬─────────┘
               ↓
        Sensor Fusion
               ↓
         Map Matching
               ↓
       Driving/Riding
         Event Model
               ↓
     ┌─────────┼──────────┐
     ↓         ↓          ↓
  Speeding   Harsh      Road
             maneuver   violation
```

The **interesting part isn't simply detecting "fast."** You could build a model that understands the *context*:

> "The phone was traveling 42 mph, experienced 0.7g lateral acceleration, followed a trajectory matching a public road, then made a rapid maneuver."

That's much more meaningful than just saying "GPS speed = 42."

One important caveat: **don't treat a phone-generated event as proof that someone committed an offense.** GPS and sensors have uncertainty, so you'd want confidence scores and multiple corroborating signals rather than automatically labeling someone based on one GPS point.

So, **yes: a readily available smartphone is sufficient for a prototype**, and I'd start with **GPS + accelerometer + gyroscope + road-map matching** before adding computer vision. 

## You

Is there anything we can do to go ahead and do something similar? Especially for, like, bikes, right? If somebody's riding a bike, you can't really tell whether they're riding a bike or not. Like, that is not really possible for a phone. They could be just driving or something, issues along that. Not to mention we can't just have them whip out their camera and have their camera always facing forward. A kid can easily manipulate that or blah, blah, blah. They really do care. Are there any technologies like utilizing other phones, GPS, anything like that to go ahead and do something about it?

## ChatGPT

Yes. The important distinction is that **you don't actually need the phone's camera to determine whether someone is probably biking**. You can treat the phone itself as an inertial sensor package.

Research has demonstrated smartphone-based classification of **walking vs. biking vs. car/bus/rail using GPS + accelerometer**, including models designed to run on ordinary smartphones. One study reported 96.8% accuracy across five transportation modes, and another specifically used GPS, accelerometer, and gyroscope for walking/running/cycling vs. motorized transportation. 

### The approach I'd investigate

Think of it as **behavioral fingerprinting**, rather than "look at the person."

```text
                 PHONE
                   │
       ┌───────────┼───────────┐
       ↓           ↓           ↓
     GNSS      Accelerometer  Gyro
       │           │           │
       └───────────┼───────────┘
                   ↓
             ML classifier
                   ↓
       ┌───────────┼───────────┐
       ↓           ↓           ↓
      CAR         BIKE       WALKING
                   │
                   ↓
            Driving/riding
              behavior
```

The model could look at things such as:

- GPS velocity and its changes
- acceleration patterns
- vibration patterns
- turning/rotation patterns
- stop/start behavior
- movement periodicity
- trajectory shape
- road geometry
- whether the trajectory corresponds to a roadway, bike path, sidewalk, etc.

The **combination** is important. GPS alone can confuse transportation modes when speeds overlap, while research consistently finds that adding accelerometer/IMU information improves classification. 

### But what if they're deliberately trying to fool it?

That's where I think your idea gets more interesting.

You shouldn't make the system:

> "Phone says bike → therefore bike."

Instead:

> **"How consistent is the entire sensor history with a bicycle trip?"**

For example, imagine:

```text
GPS:              28 mph
Accelerometer:    bicycle-like vibration
Gyroscope:        repeated small steering movements
Trajectory:       follows roadway
Map:              road permits bicycles
Time:             continuous movement

                 ↓

       BIKE PROBABILITY: HIGH
```

Versus:

```text
GPS:              28 mph
Accelerometer:    relatively smooth
Gyroscope:        little rotational movement
Trajectory:       highway-like
Movement:         sustained high speed

                 ↓

       BIKE PROBABILITY: LOW
```

You could also have a **confidence score over time**, rather than making a decision from one instant.

### And you can use *other phones*

This is probably the part you're getting at.

If multiple participating phones are nearby, you can potentially use **cooperative sensing**:

```text
Phone A ─┐
Phone B ─┼──> server/model ──> common trajectory
Phone C ─┘
```

Bluetooth/Wi-Fi signals can provide additional contextual information; research has shown that Wi-Fi and Bluetooth information can improve transportation-mode inference when combined with GPS/geographic information. 

But I wouldn't make "detect another person's phone" the core mechanism. Modern phones deliberately limit what apps can learn about nearby devices, and a phone that isn't participating in your system shouldn't be assumed to be detectable.

### The really useful architecture

If you're trying to detect **potentially dangerous riding/driving behavior**, I'd separate the problem into three models:

**1. What am I traveling in?**

```text
walking
bicycle
motor vehicle
bus/train
unknown
```

**2. Where am I?**

```text
main roadway
residential road
bike path
sidewalk
parking lot
unknown
```

**3. What am I doing?**

```text
normal movement
rapid acceleration
hard braking
sharp maneuver
unusual trajectory
repeated aggressive maneuvers
```

Then combine them:

```text
                 SENSOR DATA
                      │
          ┌───────────┼───────────┐
          ↓           ↓           ↓
      Transport      Road       Behavior
       Model         Model        Model
          │           │           │
          └─────��─────┼───────────┘
                      ↓
               Context engine
                      ↓
             Confidence + event
```

That is much more robust than trying to solve everything with a camera.

And importantly, **the system should report something like "high-confidence bicycle trajectory with unusual acceleration" rather than claiming it has definitively identified a person or that a violation occurred.** Smartphone sensors aren't reliable enough to make that distinction perfectly.

The encouraging part is that this isn't just theoretical: smartphone transportation-mode detection has already been demonstrated with ordinary phone sensors, including models that distinguish biking from driving without requiring the user to deliberately change their behavior. 

If this is for the **360/road-safety project you mentioned**, I think the next interesting question is actually **how you'd detect a dirt bike/motorcycle specifically rather than just "bicycle vs car."** That's a harder problem, but the sensor signatures give you several avenues beyond the camera.

## You

Can you detect if someone's like on a dirt bike or like a really bad motorbike versus a car?

## ChatGPT

Yes — **to a useful probability, but not with perfect certainty from a phone alone**.

The key is that a dirt bike/motorcycle and a car produce different combinations of **motion + vibration + GPS + orientation**.

### What the phone could look at

| Signal | Car | Motorcycle/dirt bike |
|---|---|---|
| GPS speed | ✅ | ✅ |
| Acceleration | Smooth-ish | Often more variable |
| Accelerometer vibration | Vehicle-dependent | Potentially distinctive |
| Gyroscope | Relatively stable | More frequent lean/rotation |
| Turning dynamics | 4-wheel trajectory | 2-wheel lean/turn behavior |
| Road trajectory | Useful | Useful |
| Engine vibration | Potentially detectable | Potentially detectable |
| Camera | Helpful but not necessary | Helpful but not necessary |

The **gyro + accelerometer combination is probably the most interesting part**. A motorcycle has to lean into turns, while a car's body generally doesn't exhibit the same roll behavior. A dirt bike also produces a different vibration/acceleration signature because of the engine, suspension, and terrain.

You could therefore train something like:

```text
Phone sensors
     │
     ├── GPS
     ├── Accelerometer
     ├── Gyroscope
     └── Magnetometer
             │
             ↓
       Sensor time series
             │
             ↓
       ML classifier
             │
       ┌─────┼─────┐
       ↓     ↓     ↓
     CAR   BIKE   MOTORCYCLE
                  │
                  ↓
             confidence
```

### But "bad dirt bike" is harder

A phone probably **can't reliably say**:

> "This is a 2022 dirt bike."

But it could potentially learn:

> **"This movement pattern is highly consistent with a two-wheeled motor vehicle."**

And then you could combine that with the road context:

```text
Motorcycle probability: 91%
Roadway probability: 97%
Speed: 47 mph
Rapid acceleration events: 4
Unusual maneuvering: high
```

That becomes much more useful than trying to identify the exact vehicle.

### There's another interesting possibility

If the phone is **mounted to the rider**, you get much better information about the rider's movement than if it's sitting in a car.

For example, during a turn:

```text
             CAR
       ┌────────────┐
       │            │
       └────────────┘
            ↻

             vs.

           RIDER
             /
            /   ← body/phone
           /
          🏍
```

The phone's gyroscope can capture the changing orientation associated with the motorcycle leaning.

However, **phone placement matters enormously**. A phone in a pocket, backpack, handlebar mount, or vehicle compartment will produce different signals. So you'd want the model trained across those situations rather than assuming one mounting position.

### I would actually build the prototype

You could collect labeled trips from:

- 🚗 car
- 🏍 motorcycle
- 🏍 dirt bike
- 🚲 bicycle
- 🚶 walking

Record:

**GPS + accelerometer + gyroscope + timestamp**

Then train a relatively small time-series model to classify the motion.

You don't need an expensive sensor system. **A modern smartphone is enough for the initial experiment.**

The really interesting research question would be whether **dirt bike vs motorcycle vs car can be distinguished reliably enough using only passive phone sensors**, and what accuracy you get under different phone placements. That's something you could test empirically rather than assuming GPS can solve it.

## You

Is there currently an algorithm to go ahead and detect something like that with accuracy?

## ChatGPT

Yes. **There are already published algorithms that do almost exactly this**, using ordinary smartphone sensors. The important caveat is that the impressive accuracy numbers come from specific datasets and test setups, so they shouldn't be interpreted as "a phone can always identify a motorcycle with 98% certainty."

One particularly relevant study developed a smartphone system that classified **car, bicycle, motorbike, bus, and walking** using sensor data. Its Random Forest model reported about **98.33% average vehicle-mode accuracy**, with **97.95% for motorbike and ~100% for car** in its test dataset. It used short sensor windows and features from accelerometer data, including time- and frequency-domain characteristics. 

There's an interesting catch, though: another study specifically found that **motorbike vs. car was one of the hardest distinctions**. A raw-data DeepCNN got about **96% motorbike accuracy**, while simpler approaches performed dramatically worse. That tells us the *model and representation of the sensor signal matter a lot*. 

### So for your idea

You could realistically have:

```text
Phone
 │
 ├── Accelerometer
 ├── Gyroscope
 ├── GPS/GNSS
 └── Magnetometer
        │
        ↓
  4–10 second window
        │
        ↓
   ML classifier
        │
        ├── Car
        ├── Motorcycle
        ├── Bicycle
        ├── Walking
        └── Unknown
```

Then separately detect the **behavior**:

```text
Vehicle = motorcycle
       +
Location = roadway
       +
Speed = high
       +
Acceleration = unusual
       +
Trajectory = unusual
       ↓
Potential unsafe riding event
```

That's much more realistic than trying to make one algorithm identify a specific dirt bike.

Also, newer work continues to show that combining **GNSS + accelerometer** can produce very high transportation-mode classification accuracy in controlled/collected datasets. 

**The biggest thing I'd want to test before building this for real is generalization:** put phones in pockets, backpacks, handlebar mounts, cars, etc., and collect actual car/bicycle/motorcycle trips. That's where the published ~98% numbers could fall substantially.

So yes — **you don't need to invent the fundamental algorithm from scratch.** There is existing research you could build from, and the interesting engineering problem would be making it robust enough for uncontrolled real-world conditions.

## You

Can you go ahead and find all these repos? A repo that can go ahead and detect very accurately between motorcycle, you have car, bicycle, walking, and other ones. An algorithm that in itself works, if it's on a GitHub repo or where it is. Or where do you find these algorithms? I want to utilize them myself. Or are they not available? If, like, just do that research for me and go ahead. There's also repos for, like, detecting, um, out of this, once you classify what sort of driving behavior. If for that driving behavior you can go ahead and classify if it was harsh, like by using different things like speed, sudden acceleration, braking, sharp turn, blah blah, aggressive maneuvers for either respective thing, mainly motorcycles and biking.

## ChatGPT

Yes. I researched this specifically as a **phone-sensor transportation classifier + harsh-driving/riding detector**, and there are several usable open-source starting points. The important finding is that **there isn't one mature GitHub repo that already does exactly “car vs bicycle vs motorcycle/dirt bike + harsh behavior” at production accuracy**. You'd combine existing pieces.

### 1. Transportation-mode detection

**** is probably the most useful research starting point. It contains the actual dataset-processing and ML code, uses smartphone sensors including accelerometer, gyroscope, magnetometer and others, and supports decision trees, random forests, neural networks and SVMs. It also has leave-one-subject-out evaluation, which is important for testing whether a model generalizes to people it hasn't seen. 

**** is another very straightforward implementation. It compares Random Forest, LightGBM, Gradient Boosting, KNN, SVM, and XGBoost using smartphone sensors. Its reported XGBoost accuracy is 97.37%, but **its classes are car/bus/train/still/walking — not motorcycle/bicycle**, so don't treat that number as motorcycle-detection accuracy. 

**** is particularly relevant to your desired classes because the SHL dataset contains **walking, running, biking, car, bus, train, subway and still**, with accelerometer, gyroscope, magnetometer, GPS and other sensors. 

**** is a smaller MATLAB implementation using accelerometer + gyroscope + magnetometer and includes still/drive/walk/run/bike. 

**** is useful if you want to investigate a GPS-only baseline. It uses GeoLife GPS trajectories to classify driving, bus, bicycle, walking, etc. Its Random Forest reached 86% in its evaluation. 

### 2. Harsh driving/riding detection

This is where I found some particularly interesting projects.

**** is probably the closest existing repo to the *riding* part of what you're describing.

It's an Android application that runs a **1D CNN on smartphone sensor data**, entirely on-device, and detects:

- normal riding
- harsh acceleration
- harsh braking
- unstable riding

It reports 115,250 training samples, 48 real ride sessions, 96.0% holdout accuracy, 0.92 macro-F1, and 98.76% in its controlled real-world validation. It uses accelerometer/gyroscope/GPS and TensorFlow Lite. 

**Important:** those numbers are **not evidence that it can identify a dirt bike vs car**. It's a two-wheeler riding-behavior model, and its README says the phone should be mounted on the bike. But the architecture is extremely relevant to your second stage.

There's also:

****

This Android project uses **GPS + accelerometer + gyroscope + magnetometer** to identify safe/unsafe acceleration/deceleration, left/right turns and lane changes, incorporating speed and other contextual factors. 

And:

****

This one explicitly experiments with smartphone accelerometer/gyroscope data for aggressive driving and compares Random Forest and LSTM approaches. Its reported accuracy is around 79–80%, with significant difficulty identifying aggressive behavior because of noisy/ambiguous labels. That's actually useful evidence because it shows why simply downloading a model and expecting extremely high real-world accuracy isn't realistic. 

### 3. A newer research-grade aggressive-driving model

There's also ****, which is much more sophisticated.

It detects:

```text
NORMAL
HARSH ACCELERATION
HARSH BRAKING
HARSH TURNING
```

using a CNN + BiLSTM + temporal attention architecture.

Its repository reports **95.85% accuracy**, with driver-level testing around 95.21%. It also explicitly incorporates physics-inspired features such as longitudinal/lateral acceleration and speed. 

But there's a major difference:

**CBANet expects vehicle telemetry/OBD-style signals**, including brake pedal position, accelerator position, engine RPM, etc. So you couldn't directly drop it onto an iPhone and expect it to work. You could, however, borrow its feature engineering and model architecture for a phone-sensor version.

---

## What I think your actual system should look like

Rather than looking for one magic repo, I'd combine these pieces:

```text
                  PHONE
                    │
        ┌───────────┼───────────┐
        │           │           │
       GPS        IMU        Magnetometer
                    │
             Accelerometer
             + Gyroscope
                    │
                    ▼
          ┌──────────────────┐
          │ Transportation   │
          │ Mode Classifier  │
          └────────┬─────────┘
                   │
       ┌───────────┼────────────┐
       ▼           ▼            ▼
      CAR       BICYCLE    MOTORCYCLE
                               │
                         (potentially
                          dirt bike)
                               │
                               ▼
                    ┌──────────────────┐
                    │ Riding Behavior  │
                    │    Classifier    │
                    └────────┬─────────┘
                             │
             ┌───────────────┼───────────────┐
             ▼               ▼               ▼
          Braking       Acceleration       Turning
             │               │               │
             └───────────────┼───────────────┘
                             ▼
                     Context / Risk
                        Assessment
```

### And I'd use these repositories differently

| Component | Starting point |
|---|---|
| Car/bike/walking classification | **US-TransportationMode** |
| Bike/car/etc. dataset | **SHL** |
| GPS-only baseline | **GPS-TransMode** |
| Smartphone riding behavior | **TeleDrive** |
| GPS + IMU driving events | **Driver Behavior Analysis** |
| Aggressive-driving methodology | **Driving Behavior Classification** |
| More advanced harsh-event architecture | **CBANet** |

The **big missing piece is motorcycle/dirt-bike classification**.

I did not find a convincing open-source repository that already gives you a pretrained, phone-only model with demonstrated real-world accuracy for:

> **car vs bicycle vs motorcycle vs dirt bike**

That is actually where I think your project could become interesting.

You could start with **car / bicycle / motorcycle / walking / bus / train / unknown**, train on existing transportation datasets, then collect your own motorcycle/dirt-bike data and fine-tune the classifier.

And I would **not initially try to distinguish “dirt bike” from “motorcycle”**. First establish:

**motorized 2-wheel vs 4-wheel vs pedal bicycle vs walking.**

Then investigate whether the IMU/vibration/trajectory signatures contain enough information to split motorized two-wheelers further.

The biggest experimental question is **phone placement**. The published models often assume a particular placement, while your application needs to work when the phone is in a pocket, backpack, vehicle mount, etc. That's the part I'd test before trusting any claimed 95–98% accuracy.

If you want to actually build this, I can next map out **exactly which GitHub repo/code/files to take from each project, which datasets to download, and how to combine them into one Python/PyTorch model rather than starting from zero.**

## You

Can you do more research? I mean, the most important part for us is biking and motorcycles, right? You can go ahead and find something with accuracy, with the best things, anything really. Um, yeah.

## ChatGPT

Yes. I dug further, specifically looking for **bicycle + motorcycle + car classification from smartphone sensors**, rather than generic transportation-mode classifiers. There is substantially better material than the first list.

### The strongest evidence I found

**1. A published system explicitly tested bicycle vs. motorbike vs. car**

The most directly relevant paper I found is *Vehicle Mode and Driving Activity Detection Based on Analyzing Sensor Data of Smartphones*. It collected smartphone accelerometer data from 10 subjects and explicitly labeled **walking, bicycle, motorbike, car, and bus**. Critically for your requirement, participants were allowed to put the phone in different locations—pocket, hand, bag, or vehicle storage—rather than requiring a special forward-facing camera. 

That makes this much closer to your proposed system than the common datasets that only distinguish "car vs walking."

The paper's system uses the accelerometer's time/frequency characteristics and vehicle-motion information. So **yes, there is an actual published algorithmic approach for distinguishing motorcycle from car and bicycle using smartphone sensing.**

---

### 2. There is an unusually large dataset containing motorcycle *and* bicycle

This is probably the most interesting thing I found for your project.

The **HTC transportation dataset** contains approximately **8,311 hours from 224 participants** and includes:

- walking
- running
- **bicycle**
- **motorcycle**
- **car**
- bus
- metro
- train
- high-speed rail
- stationary

It contains accelerometer, gyroscope and magnetometer data. 

That's a huge advantage because you aren't trying to train a motorcycle detector from 20 random trips.

There is also an open-source implementation of an LSTM-based transportation-mode model that provides access to the HTC sample data:

**[MSRLSTM-open](https://github.com/maxwang967/MSRLSTM-open)** 

This is one I'd definitely investigate if you're willing to retrain/fine-tune a model.

---

### 3. The SHL dataset is also excellent for bicycle/car classification

The **Sussex-Huawei Locomotion (SHL)** dataset has about **2,812 hours** of smartphone data and includes:

- walking
- running
- **biking**
- **car**
- bus
- train
- still

It contains accelerometer, gyroscope, magnetometer, GPS and many additional phone sensors, with different phone placements including hand, hips, torso and backpack. 

There is open-source code around the dataset, including:

**[Sussex-Huawei Locomotion Challenge implementation](https://github.com/tarekbzahid/Sussex-Huawei-Locomotion-Challenge-2018)**

And the research literature contains a high-performing approach that extracted **1,696 sensor features** and used feature selection plus classical/deep learning methods. 

So for **bicycle vs car**, SHL is particularly valuable.

---

## 4. There's another dataset I'd pay attention to: NOR-TMD

This one is especially interesting because it addresses a weakness of the older datasets.

The recently summarized **NOR-TMD** dataset has:

**609 hours / 101 participants / 57 devices**

and includes:

- bicycle
- **motorcycle**
- car
- bus
- tram
- train
- metro
- e-scooter
- boat
- walking/running/etc.

It includes accelerometer, gyroscope, magnetometer and numerous other smartphone sensors, and—importantly—was collected on **Android and iOS**, with phones in **hand, pocket and other positions**. 

That's extremely relevant to your concern about someone manipulating phone orientation or simply putting it in their pocket.

---

# So what would I actually use?

I'd change my recommendation from my previous answer.

### Transportation classifier

I would investigate this combination:

```text
                 HTC
                  +
                NOR-TMD
                  +
                 SHL
                  ↓
        ┌─────────────────────┐
        │ Sensor preprocessing│
        └──────────┬──────────┘
                   ↓
       Accelerometer + Gyro
       + Magnetometer + GPS
                   ↓
           Temporal model
        (CNN/LSTM/Transformer)
                   ↓
       ┌───────────┼───────────┐
       ↓           ↓           ↓
    BICYCLE     MOTORCYCLE     CAR
```

Rather than simply downloading someone else's `.pkl` model.

Why?

Because the datasets have **different strengths**:

| Dataset | Bike | Motorcycle | Car | Scale | Phone placement |
|---|---:|---:|---:|---:|---|
| HTC | ✅ | ✅ | ✅ | **8,311 h / 224 people** | Limited device diversity |
| NOR-TMD | ✅ | ✅ | ✅ | **609 h / 101 people** | **Hand/pocket/other** |
| SHL | ✅ | ❌ | ✅ | **2,812 h** | **Multiple placements** |
| US-TMD | ✅ | ❌ | ❌ | 31 h / 13 people | Unconstrained |

Those numbers come from the recent dataset review and the underlying dataset papers. 

---

# And for the second half: harsh riding

This is actually much easier to prototype.

There's an open-source project called **TeleDrive**:

**[TeleDrive on GitHub](https://github.com/sharansergio-creator/TeleDrive)**

It specifically performs **two-wheeler riding behavior detection from smartphone sensors**. It has:

- harsh acceleration
- harsh braking
- unstable riding
- normal riding

using an on-device **1D CNN** plus rule-based logic. Its README reports 115,250 training samples, 48 real ride sessions, 96% holdout accuracy, and 98.76% controlled real-world validation. **But its own limitations say this was one rider, one device, and Mangalore road conditions**, so I would absolutely not assume 98.76% transfers to your use case. 

That's actually a fantastic **architecture reference**, though.

You could take its concept:

```text
                IMU
                 ↓
          1-second windows
                 ↓
              1D CNN
                 ↓
        ┌────────┼────────┐
        ↓        ↓        ↓
       HARSH    HARSH   UNSTABLE
       BRAKE     ACCEL    RIDE
```

and retrain it on a much broader dataset.

---

# You can also make the behavior layer more physics-based

Instead of relying entirely on ML:

```text
GPS
 │
 ├── Speed
 └── Speed change
        ↓
Accelerometer
 │
 ├── Longitudinal acceleration
 └── Lateral acceleration
        ↓
Gyroscope
 │
 └── Angular velocity
        ↓
        ┌─────────────────────┐
        │ Event detector      │
        ├─────────────────────┤
        │ harsh braking       │
        │ harsh acceleration  │
        │ sharp corner        │
        │ instability         │
        │ unusual maneuver    │
        │ speeding            │
        └─────────────────────┘
```

There's even an open-source Flutter library called **[Tracelet](https://github.com/Ikolvi/Tracelet)** that already implements on-device telematics such as harsh braking, acceleration, cornering and speeding from GPS, and combines accelerometer/GPS for transportation-mode classification. 

That could be useful for your **engineering baseline** even if you eventually replace its classifier.

---

# The big discovery

I think your project should **not** be framed as:

> "Can we detect whether somebody is riding a motorcycle?"

That's already been demonstrated.

The harder and more interesting problem is:

> **Can we distinguish bicycle vs motorcycle vs car robustly from unconstrained smartphone sensors, then detect abnormal behavior conditional on the transportation mode?**

For example:

```text
                    PHONE
                      │
       ┌──────────────┼──────────────┐
       ↓              ↓              ↓
      GPS            IMU        Magnetometer
       │         accel + gyro         │
       └──────────────┼──────────────┘
                      ↓
              TRANSPORT MODEL
                      ↓
       ┌──────────────┼──────────────┐
       ↓              ↓              ↓
    BICYCLE       MOTORCYCLE        CAR
       │              │              │
       ↓              ↓              ↓
 bike-specific   motorcycle-     car-specific
 thresholds      specific model    model
       │              │              │
       └──────────────┼──────────────┘
                      ↓
              BEHAVIOR MODEL
                      ↓
          ┌───────────┼───────────┐
          ↓           ↓           ↓
       braking    acceleration   turning
          │           │           │
          └───────────┼───────────┘
                      ↓
               event + confidence
```

That **conditional behavior model** is important. A lateral acceleration that might be normal for a motorcycle could be unusual for a car; similarly, a vibration pattern that's normal for a dirt-road bicycle ride shouldn't automatically become "aggressive riding."

### My shortlist after the deeper search

**For transportation classification:**

1. **HTC dataset + MSRLSTM-open** — most important because it actually contains **motorcycle + bicycle + car** and is enormous. 
2. **NOR-TMD** — particularly valuable for modern, diverse devices and phone placements, and it also contains **motorcycle + bicycle + car**. 
3. **Vehicle Mode and Driving Activity paper** — most directly aligned with your exact five-class problem and unconstrained phone placement. 
4. **SHL** — excellent large-scale bicycle/car/multimodal data for improving generalization. 
5. **US-TransportationMode** — useful open-source baseline/code and reproducible feature-engineering pipeline, but it **doesn't contain motorcycle**, so I wouldn't make it your primary dataset. 

**For riding behavior:**

1. **TeleDrive** — closest open-source two-wheeler behavior implementation. 
2. **Tracelet** — useful engineering baseline for phone-based telematics. 
3. Research architectures like **CBANet** can inform a more advanced harsh-event model, but they're more useful as research references than as a drop-in phone model.

**Bottom line:** I would **not buy specialized hardware or start a model from scratch yet**. There is enough existing public data and code to build a serious prototype. The main thing you'd have to contribute is **combining the motorcycle/bicycle/car datasets, handling arbitrary phone placement, and collecting your own validation data to see whether the published accuracy survives in the real world.** 

## You

So do you suggest me train our own algorithm or find an algorithm using the dataset that you already gave me? Um, and then train it, or what?

## ChatGPT

I would **not train from zero**. I’d use the existing datasets + existing implementations as your foundation, then **fine-tune/train your own final model** for your exact use case.

### What I'd do

Think of it as three stages:

**1. Start with an existing model/codebase**

Use the existing HTC/NOR-TMD/SHL datasets and implementations to get a baseline.

Your first classifier:

```text
PHONE SENSORS
     ↓
Accelerometer
Gyroscope
GPS
Magnetometer
     ↓
Preprocessing
     ↓
Existing architecture
     ↓
Bicycle / Motorcycle / Car / Walking / Other
```

Don't spend weeks designing a novel neural network initially.

---

**2. Train your own model on the combined data**

This is where I'd make your system different.

Use the datasets that actually contain your important classes:

- **HTC** → motorcycle + bicycle + car
- **NOR-TMD** → motorcycle + bicycle + car + modern phones/placements
- **SHL** → bicycle + car + lots of different phone placements

Then split the data **by person**, not randomly by individual sensor samples.

That's extremely important.

Bad:

```text
Person A's trip
 ├── training
 └── testing
```

The model can partially memorize that person's movement.

Better:

```text
People 1–80  → TRAIN
People 81–100 → VALIDATION
People 101–120 → TEST
```

Then your accuracy actually means something.

---

### 3. Collect your own data

This is the part I'd consider essential.

Once you have a decent model:

```text
Existing datasets
       ↓
Initial model
       ↓
Your own data
       ↓
Fine-tune
       ↓
Real-world validation
```

You'd want actual examples of:

```text
🚗 Cars
🏍 Motorcycles
🏍 Dirt bikes
🚲 Bicycles
🚶 Walking
🚌 Other
```

And importantly, **different phone locations**:

```text
pocket
backpack
hand
handlebar mount
vehicle compartment
```

because that's probably going to be one of your biggest sources of failure.

---

# Then make the behavior model separate

I wouldn't make one giant model:

> "Here's sensor data → tell me vehicle + whether they're driving dangerously."

Instead:

### Model 1 — Transportation

```text
Sensor data
     ↓
Bicycle
Motorcycle
Car
Walking
Other
```

### Model 2 — Motion events

```text
Sensor data
     ↓
Acceleration
Braking
Turning
Speed
Instability
etc.
```

### Model 3 — Context

```text
GPS
  ↓
Road type
  ↓
Main road / side road / bike path / etc.
```

Then combine them.

For example:

```text
Motorcycle:       94%
Roadway:          97%
Speed:            52 mph
Hard acceleration: detected
Sharp turn:        detected
Repeated events:   detected
```

That gives you a much more useful system than one black-box prediction.

---

## One thing I'd change from my earlier recommendation

**Don't immediately combine all the datasets into one giant training set.**

First benchmark them separately.

For example:

```text
HTC
 ↓
Model A
 ↓
Test

NOR-TMD
 ↓
Model B
 ↓
Test

HTC + NOR-TMD
 ↓
Model C
 ↓
Test
```

Then determine whether combining them actually improves **motorcycle/bicycle generalization**.

You might discover that the datasets have different sensor sampling rates, coordinate conventions, phone placements, and labeling schemes. Those need to be normalized before combining them.

---

## If I were building this with you

I'd make the first milestone:

**V1**

> Given an arbitrary smartphone sensor stream, classify **walking / bicycle / motorcycle / car / other**.

Target:

```text
             F1 score
                ↑
                │
       ┌────────┴────────┐
       │                 │
   motorcycle          bicycle
       │                 │
       └────────┬────────┘
                │
              car
```

Then **V2**:

> Given that the user is on a motorcycle/bicycle, detect acceleration, braking, cornering, instability and unusual maneuvers.

Then **V3**:

> Combine transportation + behavior + GPS/map context.

And **V4**:

> Test it against completely new riders, phones, mounting positions, motorcycles, bicycles and roads.

That last step is where you find out whether you actually have a robust system rather than a model that looks great on a benchmark.

**So my answer is: use their algorithms and datasets as the starting point, but train your own model.** You're essentially taking proven research and adapting it to the exact problem you care about, rather than reinventing the entire transportation-classification field.

## You

Can you make, um, another, um machine learning like those? Can you go ahead and make a Claude prompt? You know, the datasets you just told me right now. Tell it to go ahead and clone these datasets, download them, put them into a few folders, go ahead and, um, start working, start cloning one of the best, the best base that you could possibly find, and then we can go ahead, um, and use that to go ahead and start training further.

## ChatGPT

Absolutely. I’d have Claude build this as a **reproducible research/training pipeline**, rather than immediately trying to train a giant model. This prompt tells it to locate the actual dataset repositories/downloads, clone the strongest relevant open-source implementations, normalize the datasets, establish baselines, and then train your own motorcycle/bicycle/car classifier.

:::writing{variant="document" id="58321" title="Claude Prompt — Smartphone Motorcycle/Bicycle/Car ML Research Pipeline"}
You are working on a machine-learning research project for smartphone-based transportation and riding-behavior classification.

## OBJECTIVE

Build a reproducible ML research/training pipeline that can eventually classify:

1. Motorcycle / motorbike
2. Bicycle
3. Car
4. Walking
5. Other / unknown

The primary focus is **motorcycle vs bicycle vs car**, especially motorcycle and bicycle detection using ordinary smartphone sensors without requiring the phone camera to continuously face forward.

The eventual system should also support a second-stage model for detecting riding/driving behavior such as:

- harsh acceleration
- harsh braking
- sharp cornering
- excessive lateral acceleration
- instability
- unusual/aggressive maneuvers
- abnormal speed changes

Do NOT jump directly into inventing a new architecture. First reproduce and benchmark existing research/code, then build our own improved model on top of it.

---

# PHASE 1 — RESEARCH AND REPOSITORY DISCOVERY

Before downloading anything, research the existing implementations and verify that they actually exist and are accessible.

The most important resources to investigate are:

### Transportation-mode datasets

1. HTC Transportation Dataset
   - Very important because it contains:
     - bicycle
     - motorcycle
     - car
     - walking
     - bus
     - train
     - other transportation modes
   - Large-scale smartphone sensor dataset.
   - Investigate its official publication, download location, preprocessing instructions, and any public implementations.

2. NOR-TMD
   - Investigate the most recent publicly available version.
   - Important because it includes:
     - bicycle
     - motorcycle
     - car
     - other modes
   - Pay particular attention to:
     - Android vs iOS
     - phone placement
     - sensor availability
     - sampling frequency
     - participant count
     - licensing
     - download requirements.

3. Sussex-Huawei Locomotion Dataset (SHL)
   - Important for:
     - bicycle
     - car
     - walking
     - other modes
   - Especially useful for phone-placement/generalization experiments.

4. US-TransportationMode
   - Investigate the GitHub implementation and determine whether portions of its preprocessing, feature extraction, and model evaluation can be reused.

### Existing implementations

Investigate these or the most relevant maintained forks:

- MSRLSTM-open
- US-TransportationMode
- Sussex-Huawei Locomotion Challenge implementations
- TeleDrive
- Tracelet
- Driver Behavior Analysis
- CBANet

Do not blindly trust repository README claims.

For every repository, determine:

- Is it actually accessible?
- Is it maintained?
- What license does it use?
- What dataset does it expect?
- What model does it implement?
- What classes does it support?
- What sensors does it use?
- Does it contain pretrained weights?
- Can the code actually run?
- What accuracy/F1 was actually demonstrated?
- Does the reported metric come from subject-independent testing?
- Does it require a particular phone position?

Create:

research/repository_comparison.md

with a table containing:

| Repository | Purpose | Dataset | Classes | Sensors | Model | Reported Accuracy | Subject-independent? | License | Usable? |
|---|---|---|---|---|---|---|---|---|---|

Do not copy unsupported accuracy claims from README files without checking their source.

---

# PHASE 2 — CREATE THE PROJECT STRUCTURE

Create a clean repository structure approximately like:

project-root/

    README.md

    datasets/
        raw/
            htc/
            nor_tmd/
            shl/
        processed/
            htc/
            nor_tmd/
            shl/
        metadata/

    external/
        msrlstm/
        us_transportation_mode/
        shl_baseline/
        teledrive/
        other_baselines/

    research/
        repository_comparison.md
        dataset_comparison.md
        papers.md
        experiments.md

    src/
        data/
            download/
            extraction/
            validation/
            preprocessing/
            normalization/

        features/
            accelerometer.py
            gyroscope.py
            magnetometer.py
            gps.py
            temporal.py
            frequency.py

        models/
            baseline_rf.py
            baseline_xgboost.py
            cnn.py
            lstm.py
            cnn_lstm.py
            transformer.py

        training/
            train.py
            evaluate.py
            cross_subject.py
            hyperparameter_search.py

        inference/
            predict.py

        behavior/
            harsh_acceleration.py
            harsh_braking.py
            harsh_turning.py
            instability.py

    configs/
        datasets/
        models/
        experiments/

    scripts/
        download_datasets.py
        prepare_datasets.py
        train_baseline.py
        train_model.py
        evaluate_model.py

    tests/

    requirements.txt

    pyproject.toml

---

# PHASE 3 — DOWNLOAD DATASETS

Find the legitimate official download locations for the datasets.

Do NOT scrape random mirrors if an official source exists.

Download the datasets into:

datasets/raw/

Use scripts rather than manually downloading files whenever possible.

Create:

scripts/download_datasets.py

The script should:

- check whether the dataset already exists
- avoid downloading it twice
- verify downloaded files
- print dataset size
- record source URL
- record download date
- record dataset version if available
- handle archives
- verify extraction
- fail clearly if authentication/manual acceptance is required

If a dataset cannot legally/technically be downloaded automatically, document exactly what the user must do manually and make the pipeline continue with the datasets that are available.

DO NOT bypass authentication, access controls, license restrictions, CAPTCHAs, or terms of service.

Create:

datasets/metadata/download_manifest.json

containing:

- dataset
- version
- source
- license
- download status
- local path
- size
- checksum if available

---

# PHASE 4 — UNDERSTAND EACH DATASET BEFORE MERGING

Do NOT immediately merge datasets.

For each dataset, create a preprocessing/analysis script that determines:

- available sensors
- sensor names
- units
- coordinate conventions
- sampling frequency
- timestamps
- missing values
- participant IDs
- session IDs
- transportation labels
- phone/device IDs
- phone placement
- GPS availability
- label distribution
- trip duration
- number of participants
- number of samples

Generate a report:

research/dataset_comparison.md

Include class distributions.

The most important classes are:

MOTORCYCLE
BICYCLE
CAR
WALKING
OTHER

Do not silently map labels.

Create an explicit label mapping configuration.

---

# PHASE 5 — NORMALIZE SENSOR DATA

Build a common internal schema.

Every processed sample/window should eventually look conceptually like:

timestamp
participant_id
session_id
device_id
phone_placement
dataset
label

accelerometer_x
accelerometer_y
accelerometer_z

gyroscope_x
gyroscope_y
gyroscope_z

magnetometer_x
magnetometer_y
magnetometer_z

gps_latitude
gps_longitude
gps_speed
gps_accuracy
gps_heading

sampling_rate

Do not assume every dataset has every field.

The preprocessing pipeline must explicitly mark unavailable sensors as missing rather than fabricating data.

Normalize:

- units
- timestamps
- coordinate systems
- sensor axes
- sampling rates

Document every transformation.

---

# PHASE 6 — WINDOW THE DATA

Create a common temporal-windowing system.

Start with experiments around:

- 2 seconds
- 4 seconds
- 6 seconds
- 10 seconds

Use overlap where appropriate.

Do NOT randomly split individual windows from the same participant between training and testing.

This is critical.

The default evaluation split must be participant-independent.

For example:

TRAIN:
participants A–N

VALIDATION:
different participants

TEST:
completely different participants

No participant leakage.

Also investigate session-level leakage.

---

# PHASE 7 — BUILD BASELINES FIRST

Before deep learning, train:

1. Random Forest
2. XGBoost or LightGBM
3. SVM

using engineered sensor features.

Features should include:

### Time-domain

- mean
- standard deviation
- variance
- RMS
- min
- max
- range
- median
- percentiles
- zero crossings
- signal magnitude area

### Frequency-domain

- FFT energy
- dominant frequency
- spectral entropy
- frequency-band energy

### IMU-derived

- acceleration magnitude
- gyroscope magnitude
- jerk
- angular velocity magnitude
- rolling variance

### GPS-derived

- speed
- acceleration from speed
- heading change
- trajectory curvature
- stop/start behavior

Document feature importance.

This gives us a strong interpretable baseline before deep learning.

---

# PHASE 8 — REPRODUCE AN EXISTING DEEP MODEL

Select the strongest practical open-source baseline after inspecting the repositories.

Prioritize a model that supports temporal sensor data.

Candidates include:

- LSTM
- CNN
- 1D CNN + LSTM
- CNN + BiLSTM
- temporal convolutional network
- lightweight Transformer

Do NOT select a model purely because it has the highest published accuracy.

Prefer:

- reproducibility
- subject-independent evaluation
- sensor compatibility
- computational efficiency
- ability to run on a phone eventually
- permissive licensing
- accessible code

Reproduce its baseline as closely as possible.

Save:

models/baselines/

and document the experiment.

---

# PHASE 9 — TRAIN OUR OWN MULTI-CLASS MODEL

After reproducing the baseline, train our own model.

Primary classification:

MOTORCYCLE
BICYCLE
CAR
WALKING
OTHER

Evaluate:

- accuracy
- macro precision
- macro recall
- macro F1
- per-class F1
- confusion matrix
- balanced accuracy

Motorcycle and bicycle metrics are especially important.

Do NOT optimize only overall accuracy.

A model that gets 98% overall accuracy because it is great at walking/car but poor at motorcycles is not acceptable.

Report:

Motorcycle F1
Bicycle F1
Car F1

separately.

---

# PHASE 10 — CROSS-DATASET GENERALIZATION

This is extremely important.

Perform experiments such as:

Experiment A:

Train on HTC
Test on HTC

Experiment B:

Train on HTC
Test on NOR-TMD

Experiment C:

Train on NOR-TMD
Test on HTC

Experiment D:

Train on HTC + NOR-TMD
Test on held-out NOR-TMD participants

Experiment E:

Train on HTC + NOR-TMD
Test on SHL where compatible classes exist

The goal is to determine whether the model actually generalizes.

Create:

research/cross_dataset_results.md

---

# PHASE 11 — PHONE-PLACEMENT ROBUSTNESS

Explicitly evaluate:

- pocket
- hand
- backpack
- torso
- hip
- mounted
- unknown

if the datasets provide these labels.

Run:

same-placement test

and:

cross-placement test

For example:

TRAIN:
pocket + hand

TEST:
backpack

This will tell us whether the model is actually learning transportation behavior rather than simply learning where the phone was located.

---

# PHASE 12 — MOTORCYCLE-SPECIFIC EXPERIMENT

The primary research question is:

Can smartphone IMU/GPS signals distinguish:

BICYCLE
vs
MOTORCYCLE
vs
CAR?

Create a dedicated experiment.

Do NOT combine motorcycle and bicycle into a generic "two-wheel" class.

Report the confusion matrix specifically for:

             Predicted
             Bike  Moto  Car

Actual Bike
Actual Moto
Actual Car

Then investigate which sensors contribute most:

1. accelerometer only
2. gyroscope only
3. GPS only
4. accelerometer + gyro
5. accelerometer + GPS
6. accelerometer + gyro + GPS
7. all available sensors

This ablation study is important.

---

# PHASE 13 — DIRT BIKE / MOTORCYCLE

Do NOT claim that the model can distinguish dirt bikes from motorcycles unless there is actual training/validation data supporting it.

Initially classify:

MOTORIZED_TWO_WHEELER

Then collect a small controlled dataset containing:

- street motorcycle
- dirt bike
- bicycle
- car

if legally and safely possible.

Use this only as a separate research experiment.

Determine whether vibration/IMU signatures contain enough information to distinguish:

dirt bike
vs
street motorcycle
vs
bicycle
vs
car

Do not invent accuracy.

---

# PHASE 14 — SECOND-STAGE BEHAVIOR MODEL

After transportation classification works, create a separate behavior pipeline.

Target events:

HARSH_ACCELERATION
HARSH_BRAKING
HARSH_TURNING
HIGH_LATERAL_ACCELERATION
INSTABILITY
UNUSUAL_MANEUVER
NORMAL

Start with physics-based features:

- longitudinal acceleration
- lateral acceleration
- jerk
- speed
- rate of speed change
- angular velocity
- angular acceleration
- heading change
- curvature
- GPS-derived acceleration

Then implement rule-based baselines.

Example concept:

speed + acceleration + duration + context

DO NOT hard-code arbitrary thresholds and call them scientifically validated.

Put all thresholds in configuration files and clearly label them as initial experimental thresholds.

---

# PHASE 15 — REPRODUCE / STUDY TELEDRIVE

Clone the TeleDrive repository if legally permitted.

Inspect:

- preprocessing
- windowing
- feature extraction
- model architecture
- labels
- training pipeline
- evaluation methodology

Determine exactly how its reported accuracy was calculated.

Reproduce the experiment if possible.

Then compare:

TeleDrive baseline

vs

our behavior model.

Do not copy code if its license doesn't permit it.

If the license is restrictive, use it only as a research reference and implement our own equivalent architecture.

---

# PHASE 16 — CONDITIONAL BEHAVIOR MODEL

Eventually create:

Transportation Model
        ↓
┌───────┼────────┐
↓       ↓        ↓
Bike   Moto     Car
↓       ↓        ↓
behavior-specific models

The behavior detector should know the transportation class.

For example, a lateral acceleration that is normal for a motorcycle should not automatically be classified as aggressive driving.

The model should output something like:

{
  "transport_mode": "motorcycle",
  "transport_confidence": 0.94,
  "behavior": {
    "harsh_acceleration": 0.87,
    "harsh_braking": 0.04,
    "harsh_turning": 0.73,
    "instability": 0.31
  }
}

Do not turn probabilities into accusations.

Use confidence scores.

---

# PHASE 17 — CREATE A REAL INFERENCE API

Eventually create a simple Python inference interface:

predict_transport(sensor_window)

and:

predict_behavior(sensor_window, transport_prediction)

Example:

result = predict_transport(window)

result = predict_behavior(
    window,
    transport_mode=result.mode
)

Make sure the model can eventually be exported to:

- ONNX
- TensorFlow Lite
- Core ML if practical

because the long-term goal is phone inference.

---

# PHASE 18 — PERFORMANCE TARGETS

Do not promise arbitrary accuracy.

Instead establish benchmarks.

Minimum reporting:

### Transportation

Overall accuracy
Macro F1
Motorcycle F1
Bicycle F1
Car F1

### Behavior

Harsh acceleration F1
Harsh braking F1
Harsh turning F1
Instability F1

### Generalization

Cross-participant
Cross-device
Cross-placement
Cross-dataset

### Efficiency

Model size
CPU inference latency
RAM usage

---

# PHASE 19 — EXPERIMENT TRACKING

Every experiment must save:

- configuration
- dataset version
- random seed
- train/validation/test participant IDs
- preprocessing version
- model architecture
- hyperparameters
- metrics
- confusion matrix
- model checkpoint

Use a simple JSON/CSV experiment registry if MLflow/W&B is unnecessary.

Never overwrite previous experiments.

---

# PHASE 20 — TESTING

Create automated tests for:

- dataset loading
- label mapping
- timestamp normalization
- sensor units
- windowing
- train/test leakage
- feature generation
- model output shape
- inference
- model serialization

Most importantly create a test that verifies:

NO PARTICIPANT APPEARS IN BOTH TRAIN AND TEST.

---

# FINAL DELIVERABLES

At the end, I want:

1. A working reproducible repository.
2. Downloaded/processed datasets where licensing permits.
3. Dataset documentation.
4. Existing baseline implementations cloned/referenced appropriately.
5. At least one working transportation classifier.
6. Motorcycle/bicycle/car confusion matrix.
7. Participant-independent evaluation.
8. Cross-dataset evaluation where possible.
9. At least one behavior classifier.
10. A clear README explaining exactly how to reproduce everything.
11. Saved trained model checkpoints.
12. An inference script that accepts sensor data and predicts:
    - transportation mode
    - confidence
    - behavior events
13. A research report explaining:
    - what worked
    - what failed
    - where the model generalizes
    - where it does not
    - the limitations of smartphone-only detection

---

# IMPORTANT ENGINEERING RULES

Do not fabricate datasets, repositories, accuracy numbers, pretrained models, or download links.

Do not claim "98% accurate" merely because a paper or README says so.

Always distinguish:

PUBLISHED RESULT
REPRODUCED RESULT
OUR RESULT

Do not randomly split sensor windows from the same participant into train/test.

Do not silently discard difficult motorcycle/bicycle samples.

Do not use the camera for the initial model.

Do not build around cloud inference.

The long-term goal is a model that can eventually run locally on an ordinary smartphone.

Start by inspecting the actual repositories and dataset sources. Then create the directory structure and a research plan before performing expensive training.

At the end of the first stage, give me a concise report containing:

1. Which datasets were successfully obtained.
2. Which repositories were successfully cloned.
3. Which repository/model you selected as the initial baseline and WHY.
4. Dataset class counts for motorcycle/bicycle/car.
5. What preprocessing is required.
6. What can be trained immediately.
7. Any licensing/access problems.
8. The exact next training command.
:::

This is the approach I'd use because it prevents Claude from spending hours blindly downloading everything and then discovering that two datasets use incompatible sensor formats or that an impressive published result isn't reproducible.

## You

So what is the best base in your opinion?

## ChatGPT

For **your specific goal — motorcycle vs bicycle vs car using phone sensors, with eventual harsh-riding detection — I'd use the HTC/MSRLSTM route as the primary base.**

More specifically:

### My ranking

| Base | Why I'd use it |
|---|---|
| **HTC + MSRLSTM-open** | **Best starting point for your actual classes**: motorcycle + bicycle + car, with a very large dataset |
| **NOR-TMD** | Best complementary dataset for modern devices/phone-placement robustness |
| **SHL** | Excellent for bicycle/car and generalization across phone placements |
| **TeleDrive** | Best separate starting point for **two-wheeler behavior** rather than transportation classification |
| US-TransportationMode | Good baseline code, but less relevant because motorcycle isn't the central class |

### Why HTC + MSRLSTM is my #1

Your most important distinction is:

**🏍 motorcycle ↔ 🚲 bicycle ↔ 🚗 car**

The HTC dataset actually contains those classes at substantial scale. That's more valuable to you than a model with a spectacular published accuracy on a dataset that doesn't contain motorcycles.

I'd therefore start:

```text
                 HTC
                  ↓
          MSRLSTM baseline
                  ↓
      reproduce published setup
                  ↓
        establish YOUR baseline
                  ↓
       add NOR-TMD + SHL data
                  ↓
       train improved model
                  ↓
    ┌─────────────┼─────────────┐
    ↓             ↓             ↓
 BICYCLE      MOTORCYCLE       CAR
```

Then use **TeleDrive separately** for the second problem:

```text
Transportation
      ↓
"MOTORCYCLE"
      ↓
TeleDrive-style temporal model
      ↓
Acceleration / braking / turning /
instability / unusual behavior
```

### One important change I'd make

I **wouldn't simply fine-tune the published MSRLSTM model immediately**.

I'd first reproduce it exactly and establish:

> "This is what the existing implementation achieves on its own data."

Then create your version.

That gives you a legitimate experimental progression:

**Existing model → reproduced baseline → combined datasets → improved model → your own real-world validation.**

And because motorcycle detection is your priority, I'd make **motorcycle F1 and bicycle F1** more important than overall accuracy. A model that gets 99% overall but confuses motorcycles with bicycles isn't useful for your application.

So if Claude asks **"Which base should I start implementing first?"**, I'd tell it:

> **Start with HTC + MSRLSTM-open. Reproduce that baseline first. Then incorporate NOR-TMD for motorcycle/bicycle/car diversity and phone-placement robustness. Use SHL as an additional bicycle/car/generalization dataset. Keep TeleDrive as the behavioral-classification branch.**

That's the foundation I'd choose.

---

If you want, I can:

- Ask for detailed steps to reproduce the HTC+MSRLSTM baseline
- Request guidance on incorporating NOR-TMD and SHL datasets after baseline reproduction
- Ask for a summary of challenges and pitfalls when replicating these datasets and models